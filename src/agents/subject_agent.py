"""Subject & Router Agent: classifies document type, subject, and pipeline routing."""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import DEFAULT_GROQ_MODEL, get_llm
from src.state import AgentState, SubjectClassification

SYSTEM_PROMPT = """You are the Subject & Router Agent in a document-analysis pipeline.
Analyze the provided document and classify it accurately.
Return ONLY a valid JSON object matching this schema:
{schema}

Rules:
1. document_type: 'cv', 'motivation_letter', 'official_document', 'research_paper', 'report', or 'general'.
2. needs_web_search: true ONLY for 'research_paper' or 'report' with verifiable external facts/claims; false for 'cv', 'motivation_letter', 'official_document', and 'general'.
3. needs_reference_context: true for 'cv' and 'motivation_letter' (e.g., a job description).
4. search_queries: 2-3 concise web search queries if needs_web_search is true, otherwise [].
"""


def run_subject_agent(state: AgentState) -> dict:
    """Classify the document and determine conditional routing."""
    raw_text = state.get("raw_text", "")
    reference_context = state.get("reference_context", "").strip()
    force_web = state.get("force_web_search")
    model_name = state.get("model_name") or DEFAULT_GROQ_MODEL

    llm = get_llm(state.get("groq_api_key", ""), model_name=model_name, temperature=0.0)
    json_llm = llm.bind(response_format={"type": "json_object"})

    schema = json.dumps(SubjectClassification.model_json_schema(), indent=2)
    snippet = raw_text[:6000]
    response = json_llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT.format(schema=schema)),
            HumanMessage(content=f"Document:\n\n{snippet}"),
        ]
    )
    result = SubjectClassification.model_validate_json(str(response.content))

    needs_web = result.needs_web_search if force_web is None else bool(force_web)
    missing_prompt = ""
    if result.needs_reference_context and not reference_context:
        missing_prompt = (
            f"Detected a **{result.document_type.replace('_', ' ')}** ({result.language}). "
            "Add a **Job Description / Reference Context** in the input panel for tailored matching."
        )

    return {
        "classification": result.model_dump(),
        "needs_web_search": needs_web,
        "missing_context_prompt": missing_prompt,
    }
