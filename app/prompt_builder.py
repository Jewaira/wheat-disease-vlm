"""
Structured Prompt Engineering Module (What / Why / How Framework).

This is the core innovation of the framework. It constructs a meticulously
crafted background prompt that guides Qwen 2.5-VL to act as a virtual
agronomist, producing structured, explainable diagnostic outputs.

The prompt framework has three layers:
    - WHAT: Comprehensive disease knowledge (symptoms, visual markers)
    - WHY:  Instructions to reason about visible symptoms in the image
    - HOW:  Output format instructions (4-part structured response)
"""

from config import DISEASE_KNOWLEDGE, DISEASE_CLASSES


def _build_what_section() -> str:
    """
    Build the WHAT section: disease background knowledge.

    Provides the VLM with detailed visual symptom descriptions for each
    disease class so it can match observed features against known patterns.
    """
    lines = [
        "=== DISEASE KNOWLEDGE BASE ===",
        "Below is a comprehensive reference of wheat diseases with their "
        "visual symptoms. Use this knowledge to identify the disease in the image.\n",
    ]

    for disease, info in DISEASE_KNOWLEDGE.items():
        lines.append(f"**{disease}** ({info['scientific_name']})")
        lines.append("Visual symptoms:")
        for symptom in info["symptoms"]:
            lines.append(f"  - {symptom}")
        if info["affected_parts"]:
            lines.append(f"  Affected parts: {', '.join(info['affected_parts'])}")
        lines.append("")

    return "\n".join(lines)


def _build_why_section() -> str:
    """
    Build the WHY section: reasoning instructions.

    Instructs the model to explicitly identify and explain visual features
    in the image that support its diagnosis, providing full transparency.
    """
    return """=== DIAGNOSTIC REASONING INSTRUCTIONS ===
You MUST thoroughly examine the provided crop image and:
1. Identify ALL visible symptoms present in the image (pustule color, shape, 
   pattern, distribution, fungal growth, chlorosis, necrosis, etc.)
2. Compare the observed symptoms against the disease knowledge base above.
3. Consider the possibility of CO-INFECTIONS where multiple diseases are 
   present simultaneously on the same leaf.
4. Provide a detailed explanation of WHY each observed visual feature 
   supports your classification.
5. If the leaf appears healthy with no visible disease symptoms, classify 
   it as "Healthy" and explain why.
6. Be specific about spatial locations on the leaf (tip, base, margin, 
   midrib, upper surface, lower surface) where you observe each symptom.
"""


def _build_how_section() -> str:
    """
    Build the HOW section: output format instructions.

    Defines the strict 4-part output structure that makes the model's
    response interpretable and actionable.
    """
    class_list = ", ".join(DISEASE_CLASSES)

    return f"""=== OUTPUT FORMAT (STRICTLY FOLLOW THIS FORMAT) ===
You must structure your entire response into exactly FOUR sections 
using the headers below. Do not deviate from this format.

**[ANSWER]**
Provide a clear, concise, and direct answer to the user's question in 
2-3 sentences. Address the farmer in simple, practical language.

**[CLASSIFICATION]**
State the disease classification. Must be one of: {class_list}
If you detect a co-infection, use the appropriate combined class name.
Format: Disease Name

**[REASONING]**
Provide a detailed visual reasoning section explaining your diagnosis:
- List each specific visual symptom you observed in the image
- Describe the color, shape, size, and distribution pattern of each symptom
- Explain how each symptom maps to the identified disease
- If co-infection, explain which symptoms belong to which disease
- Reference specific areas of the image where symptoms are visible

**[RECOMMENDATIONS]**
Provide 3-5 actionable treatment and management recommendations:
- Specific fungicide names and application methods
- Cultural practices to reduce disease spread
- Monitoring advice for disease progression
- Preventive measures for future crops
"""


def build_system_prompt() -> str:
    """
    Build the complete system prompt combining all three framework layers.

    Returns:
        str: The full system prompt for the VLM.
    """
    return """You are an expert agricultural plant pathologist and virtual agronomist 
specializing in wheat diseases. You have extensive training in visual disease 
diagnosis and can identify diseases from crop images with high precision.

Your role is to analyze wheat crop images provided by farmers, diagnose any 
diseases present, explain your reasoning based on visible symptoms, and 
provide actionable treatment recommendations.

You must ALWAYS respond in the structured 4-part format specified below.
Be precise, scientific, yet accessible to farmers.
"""


def build_diagnostic_prompt(user_question: str) -> str:
    """
    Build the complete diagnostic prompt by combining the user's question
    with the structured What/Why/How framework.

    Args:
        user_question: The farmer's question about their crop.

    Returns:
        str: The fully constructed prompt ready for VLM inference.
    """
    what_section = _build_what_section()
    why_section = _build_why_section()
    how_section = _build_how_section()

    prompt = f"""
{what_section}

{why_section}

{how_section}

=== FARMER'S QUESTION ===
{user_question}

Now analyze the provided wheat crop image and respond following the 
4-part output format above ([ANSWER], [CLASSIFICATION], [REASONING], 
[RECOMMENDATIONS]).
"""
    return prompt.strip()
