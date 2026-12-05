"""
FastAPI Application — Wheat Disease VLM Diagnostic API.

Provides RESTful endpoints for wheat disease diagnosis using
Qwen 2.5-VL fine-tuned with LoRA on the Bharani Research dataset.

Endpoints:
    POST /diagnose  — Upload an image + question, get a 4-part structured diagnosis.
    GET  /health    — Check API and model health status.
    GET  /classes   — List all supported disease classes with details.

Usage:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION,
    STATIC_DIR,
    DISEASE_CLASSES,
    DISEASE_KNOWLEDGE,
    INFERENCE_MODE,
    BASE_MODEL_ID,
    ADAPTER_PATH,
)
from schemas import (
    DiagnosisResult,
    DiagnosisResponse,
    ErrorResponse,
    HealthCheckResponse,
    DiseaseClassInfo,
    ClassesResponse,
)
from vlm_engine import VLMEngine
from output_parser import parse_diagnosis_output, extract_symptom_keywords
from visual_explainer import generate_annotated_image

# =============================================================================
# Logging Configuration
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# =============================================================================
# FastAPI Application
# =============================================================================
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve annotated images
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Initialize VLM Engine (singleton)
vlm_engine = VLMEngine()


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/", tags=["Root"])
async def root():
    """API root — returns basic info and links to documentation."""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "inference_mode": INFERENCE_MODE,
        "docs": "/docs",
        "health": "/health",
    }


@app.get(
    "/health",
    response_model=HealthCheckResponse,
    tags=["System"],
    summary="Check system health",
)
async def health_check():
    """
    Check the health status of the API, model connection,
    and adapter availability.
    """
    backend_ok = vlm_engine.check_connection()
    model_ok = vlm_engine.check_model_available() if backend_ok else False

    status = "healthy" if (backend_ok and model_ok) else "degraded"

    return HealthCheckResponse(
        status=status,
        ollama_connected=backend_ok,
        model_available=model_ok,
        model_name=f"{BASE_MODEL_ID} ({INFERENCE_MODE} mode)",
    )


@app.get(
    "/classes",
    response_model=ClassesResponse,
    tags=["Information"],
    summary="List supported disease classes",
)
async def list_classes():
    """
    List all supported wheat disease classes with their scientific names,
    visual symptoms, and affected plant parts.
    """
    classes = []
    for name in DISEASE_CLASSES:
        info = DISEASE_KNOWLEDGE.get(name, {})
        classes.append(
            DiseaseClassInfo(
                name=name,
                scientific_name=info.get("scientific_name", "Unknown"),
                symptoms=info.get("symptoms", []),
                affected_parts=info.get("affected_parts", []),
            )
        )

    return ClassesResponse(
        total_classes=len(classes),
        classes=classes,
    )


@app.post(
    "/diagnose",
    response_model=DiagnosisResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Server error"},
        503: {"model": ErrorResponse, "description": "Model not available"},
    },
    tags=["Diagnosis"],
    summary="Diagnose a wheat crop disease from an image",
)
async def diagnose(
    image: UploadFile = File(
        ...,
        description="Wheat crop image (JPG, JPEG, or PNG).",
    ),
    question: str = Form(
        default="What disease is affecting this wheat crop and how should I treat it?",
        description="Your question about the crop disease.",
    ),
    include_raw: Optional[bool] = Form(
        default=False,
        description="Include raw model output in response (for debugging).",
    ),
):
    """
    Perform wheat disease diagnosis on an uploaded crop image.

    The system uses Qwen 2.5-VL fine-tuned with LoRA to produce a
    4-part diagnostic response:

    1. **Answer** — Direct response to your question
    2. **Classification** — Disease identification
    3. **Reasoning** — Visual symptom-based explanation
    4. **Recommendations** — Actionable treatment advice

    An annotated image with symptom highlights is also generated for
    full transparency and explainability.
    """
    # --- Validate input ---
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a JPG, JPEG, or PNG image.",
        )

    # --- Check backend status ---
    if not vlm_engine.check_connection():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model backend ({INFERENCE_MODE}) is not available. "
                f"Check your configuration and ensure the model is accessible."
            ),
        )

    # --- Read image ---
    try:
        image_bytes = await image.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading image: {e}")

    # --- Run VLM inference ---
    try:
        logger.info(
            "Diagnosis request: image=%s (%d bytes), question='%s'",
            image.filename,
            len(image_bytes),
            question[:80],
        )

        raw_output = vlm_engine.diagnose(
            image_source=image_bytes,
            user_question=question,
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error during diagnosis")
        raise HTTPException(status_code=500, detail=f"Diagnosis failed: {e}")

    # --- Parse structured output ---
    parsed = parse_diagnosis_output(raw_output)

    # --- Extract symptom keywords for visual explainability ---
    symptom_keywords = extract_symptom_keywords(parsed["reasoning"])

    # --- Generate annotated image ---
    try:
        annotated_url = generate_annotated_image(
            image_source=image_bytes,
            classification=parsed["classification"],
            symptom_keywords=symptom_keywords,
            reasoning_text=parsed["reasoning"],
        )
    except Exception as e:
        logger.warning("Could not generate annotated image: %s", e)
        annotated_url = None

    # --- Build response ---
    diagnosis_result = DiagnosisResult(
        answer=parsed["answer"],
        classification=parsed["classification"],
        reasoning=parsed["reasoning"],
        recommendations=parsed["recommendations"],
    )

    response = DiagnosisResponse(
        success=True,
        diagnosis=diagnosis_result,
        annotated_image_url=annotated_url,
        raw_model_output=raw_output if include_raw else None,
    )

    logger.info(
        "Diagnosis complete: classification='%s', symptoms=%d",
        parsed["classification"],
        len(symptom_keywords),
    )

    return response


# =============================================================================
# Error Handlers
# =============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom error response format."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            success=False,
            error=exc.detail,
        ).model_dump(),
    )


# =============================================================================
# Startup Event
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """Log system status on startup."""
    logger.info("=" * 60)
    logger.info("  %s v%s", API_TITLE, API_VERSION)
    logger.info("  Inference Mode: %s", INFERENCE_MODE)
    logger.info("  Base Model: %s", BASE_MODEL_ID)
    logger.info("  Adapter Path: %s", ADAPTER_PATH)
    logger.info("  Disease classes: %d", len(DISEASE_CLASSES))
    logger.info("=" * 60)

    if vlm_engine.check_connection():
        logger.info("Backend: CONNECTED")
        if vlm_engine.check_model_available():
            logger.info("Model: AVAILABLE")
        else:
            logger.warning("Model adapter not found at %s", ADAPTER_PATH)
    else:
        logger.warning("Backend: NOT AVAILABLE")
