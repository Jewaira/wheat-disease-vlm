"""
Configuration module for the Wheat Disease VLM Diagnostic Framework.
"""

import os

# =============================================================================
# Inference Mode Configuration
# =============================================================================
INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local")

# =============================================================================
# Local Model Configuration
# =============================================================================
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
ADAPTER_PATH = os.getenv(
    "ADAPTER_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_wheat_adapter")
)
USE_4BIT = True

# =============================================================================
# Colab/Remote Configuration
# =============================================================================
COLAB_API_URL = os.getenv("COLAB_API_URL", "http://localhost:8001")

# =============================================================================
# Legacy Ollama Configuration
# =============================================================================
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")

# =============================================================================
# Generation Parameters
# =============================================================================
GENERATION_CONFIG = {
    "temperature": 0.3,
    "top_p": 0.9,
    "max_tokens": 512,
    "seed": 42,
}

# =============================================================================
# System Prompt (matches training data exactly)
# =============================================================================
# Identical to the prompts in the training data (data/build_full_dataset.py).
SYSTEM_PROMPT = "You are a highly precise agricultural diagnostic AI specialising in wheat disease identification, trained on thousands of wheat disease images from the Bharani Research dataset.\n\nDiagnostic Cheat Sheet:\n- Yellow Rust      : Bright YELLOW pustules in distinct LINEAR STRIPES along leaf veins.\n- Brown Rust       : Scattered, RANDOM orange-brown circular pustules (NO stripes).\n- Powdery Mildew   : WHITE/GRAY FLUFFY powdery fungal patches on leaf surface; NO raised pustules.\n- Leaf Blight      : DARK BROWN OVAL lesions with lighter tan/grey centres and dark margins; NO pustules.\n- Stem Rust        : LARGE DARK REDDISH-BROWN pustules with RAGGED TORN epidermis edges; mainly on stems.\n- Healthy          : UNIFORM GREEN with NO pustules, lesions, or fungal growth whatsoever.\n- Co-infections    : Look for MULTIPLE symptom types present SIMULTANEOUSLY on the same leaf.\n\nAlways output your diagnosis in the strict 4-part format shown below."

USER_PROMPT_TEMPLATE = "What disease is affecting this wheat crop? Analyse the image carefully and provide the diagnosis in the strict 4-part format:\n[Answer]\n[Classification]\n[Reasoning]\n[Recommendations]"

# =============================================================================
# Disease Classes
# =============================================================================
DISEASE_CLASSES = [
    "Brown rust",
    "Brown rust + Yellow rust",
    "Brown + Yellow + Powdery Mildew",
    "Healthy",
    "Leaf blight",
    "Powdery mildew",
    "Stem rust",
    "Yellow rust",
    "Yellow rust + Powdery mildew",
]

# =============================================================================
# Disease Knowledge Base
# =============================================================================
DISEASE_KNOWLEDGE = {
    "Brown rust": {
        "scientific_name": "Puccinia triticina",
        "symptoms": [
            "Small, circular to slightly elliptical orange-brown pustules (uredia)",
            "Pustules mainly on the upper leaf surface",
            "Randomly scattered without a clear pattern",
            "Ruptured epidermis around pustules releasing powdery spores",
            "Yellowing (chlorosis) around pustule sites",
        ],
        "affected_parts": ["Leaves", "Leaf sheaths"],
    },
    "Yellow rust": {
        "scientific_name": "Puccinia striiformis f. sp. tritici",
        "symptoms": [
            "Bright yellow to orange-yellow pustules (uredia)",
            "Pustules arranged in distinct linear stripes along leaf veins",
            "Parallel rows of pustules following vein pattern",
            "Chlorotic streaks between pustule rows",
            "Severe infections cause leaf drying from tip downward",
        ],
        "affected_parts": ["Leaves", "Leaf sheaths", "Glumes", "Awns"],
    },
    "Stem rust": {
        "scientific_name": "Puccinia graminis f. sp. tritici",
        "symptoms": [
            "Large, dark reddish-brown to black pustules (uredia)",
            "Pustules on stems, leaf sheaths, and sometimes leaves",
            "Ragged, torn epidermis around pustules",
            "Pustules coalesce forming large irregular patches",
            "Stems may weaken and lodge in severe cases",
        ],
        "affected_parts": ["Stems", "Leaf sheaths", "Leaves", "Spikes"],
    },
    "Powdery mildew": {
        "scientific_name": "Blumeria graminis f. sp. tritici",
        "symptoms": [
            "White to grayish powdery fungal growth on leaf surface",
            "Cotton-like or fluffy mycelial patches",
            "Patches may coalesce covering large leaf areas",
            "Chlorosis and necrosis beneath fungal colonies",
            "Dark cleistothecia may appear as black dots",
        ],
        "affected_parts": ["Leaves", "Stems", "Spikes"],
    },
    "Leaf blight": {
        "scientific_name": "Bipolaris sorokiniana / Alternaria triticina",
        "symptoms": [
            "Elongated, oval, or irregular dark brown lesions",
            "Lesions often with a lighter tan or gray center",
            "Lesions may have concentric ring patterns",
            "Margins of lesions are dark brown to black",
            "Severe cases cause complete leaf necrosis and dieback",
        ],
        "affected_parts": ["Leaves", "Leaf sheaths"],
    },
    "Healthy": {
        "scientific_name": "N/A",
        "symptoms": [
            "Uniform green coloration across the leaf",
            "No visible lesions, pustules, or discoloration",
            "Intact leaf surface without fungal growth",
            "Normal leaf turgidity and shape",
        ],
        "affected_parts": [],
    },
    "Brown rust + Yellow rust": {
        "scientific_name": "Co-infection: P. triticina + P. striiformis",
        "symptoms": [
            "Both orange-brown and yellow pustules on the same leaf",
            "Yellow pustules in linear stripes AND scattered brown pustules",
            "Mixed chlorotic patterns from both infections",
            "Overlapping symptom zones with dual pustule morphology",
        ],
        "affected_parts": ["Leaves", "Leaf sheaths"],
    },
    "Brown + Yellow + Powdery Mildew": {
        "scientific_name": "Triple co-infection: P. triticina + P. striiformis + B. graminis",
        "symptoms": [
            "Simultaneous presence of brown pustules, yellow striped pustules, and white powdery growth",
            "Complex overlapping lesion patterns",
            "Severe chlorosis and necrosis from combined pathogen load",
            "Powdery mildew patches interspersed with rust pustules",
        ],
        "affected_parts": ["Leaves", "Leaf sheaths", "Stems"],
    },
    "Yellow rust + Powdery mildew": {
        "scientific_name": "Co-infection: P. striiformis + B. graminis",
        "symptoms": [
            "Yellow striped pustules alongside white powdery fungal patches",
            "Linear yellow pustule rows with interspersed powdery growth",
            "Combined chlorosis from both pathogens",
            "Leaf surface showing both raised pustules and flat mycelial growth",
        ],
        "affected_parts": ["Leaves", "Stems"],
    },
}

# =============================================================================
# File Paths
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
EXAMPLES_DIR = os.path.join(BASE_DIR, "examples")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(EXAMPLES_DIR, exist_ok=True)

# =============================================================================
# API Settings
# =============================================================================
API_TITLE = "Wheat Disease VLM Diagnostic API"
API_DESCRIPTION = """
Explainable crop disease diagnostic framework using Qwen 2.5-VL fine-tuned
with LoRA on the Bharani Research wheat disease dataset.
"""
API_VERSION = "2.0.0"
