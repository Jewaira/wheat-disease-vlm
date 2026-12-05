"""
Output Parser — Extracts the 4-Part Structured Diagnostic Response.

Parses the raw VLM output into four distinct, well-defined sections:
    1. Answer         — Direct response to the farmer
    2. Classification — Disease name
    3. Reasoning      — Visual symptom-based explanation
    4. Recommendations — Actionable treatment advice

This module effectively dismantles the "black-box" paradigm by
ensuring every prediction is accompanied by transparent reasoning.

Handles both output formats:
  - Fine-tuned format: [Answer], [Classification], [Reasoning], [Recommendations]
  - Legacy format:     [ANSWER], [CLASSIFICATION], [REASONING], [RECOMMENDATIONS]
"""

import re
import logging
from typing import Dict

from config import DISEASE_CLASSES

logger = logging.getLogger(__name__)


def parse_diagnosis_output(raw_output: str) -> Dict[str, str]:
    """
    Parse the raw VLM output into 4 structured sections.

    Handles both the fine-tuned model's format ([Answer]) and the
    legacy zero-shot format ([ANSWER]). Case-insensitive matching.

    Args:
        raw_output: Raw text output from the VLM.

    Returns:
        Dictionary with keys: answer, classification, reasoning, recommendations.
        If a section cannot be parsed, a fallback message is provided.
    """
    sections = {
        "answer": "",
        "classification": "",
        "reasoning": "",
        "recommendations": "",
    }

    # Patterns that handle both [Answer] and [ANSWER] formats,
    # with or without markdown bold (**), and flexible whitespace
    patterns = {
        "answer": r"\*{0,2}\[(?:ANSWER|Answer)\]\*{0,2}\s*\n?(.*?)(?=\*{0,2}\[(?:CLASSIFICATION|Classification)\]|\Z)",
        "classification": r"\*{0,2}\[(?:CLASSIFICATION|Classification)\]\*{0,2}\s*\n?(.*?)(?=\*{0,2}\[(?:REASONING|Reasoning)\]|\Z)",
        "reasoning": r"\*{0,2}\[(?:REASONING|Reasoning)\]\*{0,2}\s*\n?(.*?)(?=\*{0,2}\[(?:RECOMMENDATIONS|Recommendations)\]|\Z)",
        "recommendations": r"\*{0,2}\[(?:RECOMMENDATIONS|Recommendations)\]\*{0,2}\s*\n?(.*?)(?=\Z)",
    }

    for section_name, pattern in patterns.items():
        match = re.search(pattern, raw_output, re.DOTALL | re.IGNORECASE)
        if match:
            content = match.group(1).strip()
            sections[section_name] = content
            logger.debug("Parsed [%s]: %d characters", section_name.upper(), len(content))
        else:
            logger.warning("Could not parse [%s] section from model output.", section_name.upper())

    # Post-process classification to validate against known classes
    sections["classification"] = _validate_classification(sections["classification"])

    # If no sections were parsed, treat entire output as the answer
    if not any(sections.values()):
        logger.warning("No structured sections found. Using raw output as answer.")
        sections["answer"] = raw_output.strip()
        sections["classification"] = "Unknown"
        sections["reasoning"] = "The model output was not in the expected structured format."
        sections["recommendations"] = "Please consult a local agricultural extension officer for diagnosis."

    return sections


def _validate_classification(raw_classification: str) -> str:
    """
    Validate and normalize the classification against known disease classes.

    Performs fuzzy matching to handle minor variations in model output
    (e.g., extra whitespace, different casing, slight name differences).

    Args:
        raw_classification: Raw classification text from the model.

    Returns:
        The matched disease class name, or the original text if no match.
    """
    if not raw_classification:
        return "Unknown"

    cleaned = raw_classification.strip().strip("*").strip()

    # Handle multi-line classification (take first line only)
    if "\n" in cleaned:
        cleaned = cleaned.split("\n")[0].strip()

    # Exact match (case-insensitive)
    for disease in DISEASE_CLASSES:
        if cleaned.lower() == disease.lower():
            return disease

    # Partial / fuzzy match
    for disease in DISEASE_CLASSES:
        if disease.lower() in cleaned.lower() or cleaned.lower() in disease.lower():
            logger.info(
                "Fuzzy-matched classification '%s' -> '%s'", cleaned, disease
            )
            return disease

    # Check for scientific name matches
    scientific_map = {
        "puccinia triticina": "Brown rust",
        "puccinia striiformis": "Yellow rust",
        "puccinia graminis": "Stem rust",
        "blumeria graminis": "Powdery mildew",
        "bipolaris sorokiniana": "Leaf blight",
        "alternaria triticina": "Leaf blight",
    }
    for sci_name, disease in scientific_map.items():
        if sci_name in cleaned.lower():
            logger.info("Matched scientific name '%s' -> '%s'", cleaned, disease)
            return disease

    logger.warning("Classification '%s' not in known classes.", cleaned)
    return cleaned


def extract_symptom_keywords(reasoning_text: str) -> list:
    """
    Extract key symptom keywords from the reasoning section.

    These keywords are used by the visual_explainer module to generate
    annotated images highlighting observed symptoms.

    Args:
        reasoning_text: The reasoning section from the parsed output.

    Returns:
        List of symptom keyword strings found in the reasoning.
    """
    # Symptom vocabulary for keyword extraction
    symptom_keywords = [
        "pustule", "pustules", "uredia", "uredinia",
        "chlorosis", "chlorotic", "yellowing", "yellow",
        "necrosis", "necrotic", "brown", "dark",
        "lesion", "lesions", "spot", "spots",
        "stripe", "stripes", "linear", "parallel",
        "powdery", "mycelium", "fungal", "growth",
        "orange", "reddish", "black", "white", "gray",
        "tip", "margin", "base", "midrib", "surface",
        "drying", "wilting", "withering",
        "scattered", "coalescing", "ruptured", "epidermis",
        "cleistothecia", "fruiting", "spore", "spores",
    ]

    reasoning_lower = reasoning_text.lower()
    found = []
    for keyword in symptom_keywords:
        if keyword in reasoning_lower:
            found.append(keyword)

    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for kw in found:
        if kw not in seen:
            seen.add(kw)
            unique.append(kw)

    return unique
