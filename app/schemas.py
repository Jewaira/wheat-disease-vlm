"""
Pydantic Schemas for Request/Response Models.

Defines strict data contracts for the FastAPI endpoints,
ensuring type safety and automatic validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# =============================================================================
# Response Models
# =============================================================================

class DiagnosisResult(BaseModel):
    """The 4-part structured diagnostic output from the VLM."""

    answer: str = Field(
        ...,
        description="Direct, concise answer to the farmer's question.",
        examples=["Your wheat crop appears to be infected with Yellow rust..."],
    )
    classification: str = Field(
        ...,
        description="Disease classification from the supported class list.",
        examples=["Yellow rust"],
    )
    reasoning: str = Field(
        ...,
        description="Detailed visual reasoning explaining the diagnosis.",
        examples=["The image shows bright yellow pustules arranged in linear stripes..."],
    )
    recommendations: str = Field(
        ...,
        description="Actionable treatment and management recommendations.",
        examples=["1. Apply propiconazole fungicide at 0.1% concentration..."],
    )


class DiagnosisResponse(BaseModel):
    """Full response from the /diagnose endpoint."""

    success: bool = Field(
        True,
        description="Whether the diagnosis was successful.",
    )
    diagnosis: DiagnosisResult = Field(
        ...,
        description="The structured 4-part diagnostic result.",
    )
    annotated_image_url: Optional[str] = Field(
        None,
        description="URL to the annotated image with symptom highlights.",
    )
    raw_model_output: Optional[str] = Field(
        None,
        description="Raw text output from the VLM (for debugging).",
    )


class ErrorResponse(BaseModel):
    """Error response model."""

    success: bool = Field(False)
    error: str = Field(..., description="Error message describing what went wrong.")
    detail: Optional[str] = Field(None, description="Additional error details.")


class HealthCheckResponse(BaseModel):
    """Response from the /health endpoint."""

    status: str = Field(..., description="API health status.", examples=["healthy"])
    ollama_connected: bool = Field(
        ..., description="Whether Ollama is reachable."
    )
    model_available: bool = Field(
        ..., description="Whether the required VLM model is pulled in Ollama."
    )
    model_name: str = Field(
        ..., description="Name of the configured VLM model."
    )


class DiseaseClassInfo(BaseModel):
    """Information about a single disease class."""

    name: str = Field(..., description="Disease name.")
    scientific_name: str = Field(..., description="Scientific/pathogen name.")
    symptoms: List[str] = Field(..., description="Key visual symptoms.")
    affected_parts: List[str] = Field(..., description="Plant parts affected.")


class ClassesResponse(BaseModel):
    """Response from the /classes endpoint."""

    total_classes: int = Field(..., description="Total number of disease classes.")
    classes: List[DiseaseClassInfo] = Field(..., description="List of disease classes.")
