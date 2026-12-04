"""Correction & Synthesis Agent: detects errors, missing info, contradictions, and proposes edits."""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import DEFAULT_GROQ_MODEL, get_llm
from src.state import AgentState, CorrectionOutput

SYSTEM_PROMPT = """You are the Correction & Synthesis Agent in a multi-agent document assistant.
Inspect the document carefully and return ONLY a valid JSON object matching this schema:
{schema}

Guidelines:
1. Check grammar, spelling, punctuation, clarity, and tone appropriate to the document type.
2. Check internal coherence (contradictions in dates, numbers, names, claims) and missing information.
3. If Reference Context (e.g., a job description) is provided, evaluate alignment and propose tailored improvements.
4. If Web Research Findings are provided, fact-check claims in the document against them and flag inaccuracies.
5. For `edits` (maximum 15 most impactful edits):
   - `id`: unique short ID ('edit_1', 'edit_2', ...).
   - `original_text`: MUST be a NON-EMPTY, EXACT verbatim substring from the original document (never ""). Keep each snippet focused (a phrase or sentence).
   - `suggested_text`: the improved replacement text.
   - `category`: one of 'grammar', 'fact_check', 'coherence', 'missing_info', 'style'.
   - `reason`: concise explanation in the document's language.
6. Put missing sections or absent details in `missing_information` (not as empty-original edits).
7. Provide a clear, structured `synthesis` in the same language as the document.
"""


def run_correction_agent(state: AgentState) -> dict:
    """Analyze the document and generate structured edits, issues, and synthesis."""
    raw_text = state.get("raw_text", "")
    classification = state.get("classification", {})
    reference_context = state.get("reference_context", "").strip()
    web_summary = state.get("web_summary", "").strip()
    model_name = state.get("model_name") or DEFAULT_GROQ_MODEL

    llm = get_llm(state.get("groq_api_key", ""), model_name=model_name, temperature=0.1)
    json_llm = llm.bind(response_format={"type": "json_object"})

    context_parts = [
        f"Document Type: {classification.get('document_type', 'general')}",
        f"Subject: {classification.get('subject', 'Unknown')}",
        f"Language: {classification.get('language', 'Unknown')}",
    ]
    if reference_context:
        context_parts.append(f"\n### Reference Context (e.g. Job Description)\n{reference_context[:4000]}")
    if web_summary:
        context_parts.append(f"\n### Web Research Findings\n{web_summary[:5000]}")

    context_parts.append(f"\n### Original Document\n{raw_text[:12000]}")

    schema = json.dumps(CorrectionOutput.model_json_schema(), indent=2)
    response = json_llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT.format(schema=schema)),
            HumanMessage(content="\n".join(context_parts)),
        ]
    )
    result = CorrectionOutput.model_validate_json(str(response.content))

    return {
        "edits": [e.model_dump() for e in result.edits],
        "contradictions": result.contradictions,
        "missing_information": result.missing_information,
        "synthesis": result.synthesis,
    }
