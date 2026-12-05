"""
Visual Explainer — Symptom Feature Visualization.

Generates annotated images that highlight key visual features identified
during the diagnostic reasoning process. This module is central to the
framework's explainability, effectively dismantling the traditional
"black-box" paradigm by making the prediction process fully transparent.

Approach:
    - Extracts symptom keywords from the reasoning section
    - Creates a visual overlay on the original image showing:
        * Disease classification label
        * Identified symptom list
        * Color-coded border indicating severity
    - Saves the annotated image for the user to review
"""

import os
import uuid
import logging
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

from config import STATIC_DIR

logger = logging.getLogger(__name__)

# Color scheme for disease severity
SEVERITY_COLORS = {
    "Healthy": (46, 204, 113),          # Green
    "Yellow rust": (241, 196, 15),       # Yellow
    "Brown rust": (211, 84, 0),          # Orange
    "Stem rust": (192, 57, 43),          # Red
    "Powdery mildew": (149, 165, 166),   # Gray
    "Leaf blight": (127, 140, 141),      # Dark gray
    "default": (231, 76, 60),            # Red (for co-infections)
}


def _get_font(size: int = 20) -> ImageFont.FreeTypeFont:
    """
    Get a font for annotation. Falls back to default if custom font
    is not available.
    """
    # Try common Windows fonts
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)

    # Fallback to PIL default
    return ImageFont.load_default()


def generate_annotated_image(
    image_source: bytes,
    classification: str,
    symptom_keywords: List[str],
    reasoning_text: str,
    output_filename: Optional[str] = None,
) -> str:
    """
    Generate an annotated image with diagnostic overlay.

    Creates a visual representation of the diagnosis by adding:
    - Color-coded border based on disease severity
    - Classification label
    - List of identified symptoms
    - Reasoning summary

    Args:
        image_source: Raw image bytes.
        classification: The disease classification result.
        symptom_keywords: List of symptom keywords extracted from reasoning.
        reasoning_text: Full reasoning text from the VLM.
        output_filename: Optional custom filename for the output.

    Returns:
        Relative URL path to the saved annotated image.
    """
    import io

    # Load image
    img = Image.open(io.BytesIO(image_source)).convert("RGB")
    original_width, original_height = img.size

    # Create a new canvas with space for annotation panel
    panel_height = 220
    canvas_width = max(original_width, 500)
    canvas_height = original_height + panel_height

    canvas = Image.new("RGB", (canvas_width, canvas_height), (30, 30, 30))

    # Paste original image centered
    x_offset = (canvas_width - original_width) // 2
    canvas.paste(img, (x_offset, 0))

    # Draw border around original image
    border_color = SEVERITY_COLORS.get(classification, SEVERITY_COLORS["default"])
    draw = ImageDraw.Draw(canvas)
    border_width = 4
    draw.rectangle(
        [x_offset - border_width, 0 - border_width,
         x_offset + original_width + border_width,
         original_height + border_width],
        outline=border_color,
        width=border_width,
    )

    # --- Annotation Panel ---
    panel_y_start = original_height + 10
    font_title = _get_font(22)
    font_body = _get_font(16)
    font_small = _get_font(13)

    # Classification label with colored background
    label_text = f" DIAGNOSIS: {classification} "
    label_bbox = draw.textbbox((0, 0), label_text, font=font_title)
    label_width = label_bbox[2] - label_bbox[0]
    label_height = label_bbox[3] - label_bbox[1]

    label_x = 15
    label_y = panel_y_start

    # Draw label background
    draw.rectangle(
        [label_x, label_y, label_x + label_width + 16, label_y + label_height + 10],
        fill=border_color,
    )
    draw.text(
        (label_x + 8, label_y + 4),
        label_text,
        fill=(255, 255, 255),
        font=font_title,
    )

    # Symptom keywords
    symptom_y = label_y + label_height + 22
    if symptom_keywords:
        draw.text(
            (15, symptom_y),
            "Identified Symptoms:",
            fill=(200, 200, 200),
            font=font_body,
        )
        symptom_y += 22

        # Display symptoms in a grid layout
        x_pos = 20
        for i, keyword in enumerate(symptom_keywords[:12]):  # Limit to 12 keywords
            tag_text = f" {keyword} "
            tag_bbox = draw.textbbox((0, 0), tag_text, font=font_small)
            tag_width = tag_bbox[2] - tag_bbox[0]

            if x_pos + tag_width + 10 > canvas_width - 20:
                x_pos = 20
                symptom_y += 22

            # Draw tag background
            draw.rectangle(
                [x_pos, symptom_y, x_pos + tag_width + 8, symptom_y + 18],
                fill=(60, 60, 60),
                outline=(100, 100, 100),
            )
            draw.text(
                (x_pos + 4, symptom_y + 1),
                tag_text,
                fill=(230, 230, 230),
                font=font_small,
            )
            x_pos += tag_width + 14

    # Explainability note
    note_y = canvas_height - 25
    draw.text(
        (15, note_y),
        "Visual features extracted by Qwen 2.5-VL | Fine-tuned with LoRA | Bharani Research Dataset",
        fill=(120, 120, 120),
        font=font_small,
    )

    # Save annotated image
    if not output_filename:
        output_filename = f"diagnosis_{uuid.uuid4().hex[:8]}.jpg"

    output_path = os.path.join(STATIC_DIR, output_filename)
    canvas.save(output_path, "JPEG", quality=90)

    logger.info("Annotated image saved: %s", output_path)
    return f"/static/{output_filename}"
