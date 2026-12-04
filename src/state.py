"""Pydantic schemas and LangGraph state definitions."""

from typing import Literal, TypedDict
from pydantic import BaseModel, Field

DocumentType = Literal[
    "cv",
    "motivation_letter",
    "official_document",
    "research_paper",
    "report",
    "general",
]

EditCategory = Literal[
    "grammar",
    "fact_check",
    "coherence",
    "missing_info",
    "style",
]


class SubjectClassification(BaseModel):
    """Output of the Subject & Router Agent."""

    document_type: DocumentType = Field(
        description="Detected category of the document."
    )
    subject: str = Field(
        description="Concise summary of the document's main topic or purpose."
    )
    language: str = Field(
        description="Primary language of the document (e.g., 'French', 'English')."
    )
    needs_web_search: bool = Field(
        description="True only if external factual verification on the web is needed (e.g., research_paper, factual report)."
    )
    needs_reference_context: bool = Field(
        description="True if the document should be compared against a user-provided reference (e.g., job description for a CV or motivation letter)."
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="2-3 focused web search queries if needs_web_search is True; otherwise empty.",
    )
    routing_reason: str = Field(
        description="Brief explanation of why this pipeline route was chosen."
    )


class ProposedEdit(BaseModel):
    """A single proposed modification awaiting user approval."""

    id: str = Field(description="Unique short identifier such as 'edit_1'.")
    original_text: str = Field(
        description="Exact verbatim substring from the original document to replace (must match character-for-character)."
    )
    suggested_text: str = Field(
        description="Improved or corrected replacement text."
    )
    category: EditCategory = Field(
        description="Type of issue addressed by this edit."
    )
    reason: str = Field(
        description="Clear explanation of why this change is recommended."
    )


class CorrectionOutput(BaseModel):
    """Structured output produced by the Correction & Synthesis Agent."""

    edits: list[ProposedEdit] = Field(
        default_factory=list,
        description="List of concrete, verbatim-anchored edits to improve the document.",
    )
    contradictions: list[str] = Field(
        default_factory=list,
        description="Detected internal contradictions or factual mismatches.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Important missing details, sections, or context.",
    )
    synthesis: str = Field(
        description="Structured summary/synthesis of the document in the document's language."
    )


class SearchResultItem(BaseModel):
    """Normalized Tavily search result."""

    query: str
    title: str
    url: str
    content: str


class AgentState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes."""

    # Inputs
    raw_text: str
    reference_context: str
    force_web_search: bool | None  # None = auto-route, True/False = user override
    groq_api_key: str
    tavily_api_key: str
    model_name: str

    # Subject & Router Agent outputs
    classification: dict
    needs_web_search: bool
    missing_context_prompt: str

    # Search Web Agent outputs
    web_findings: list[dict]
    web_summary: str

    # Correction Agent outputs
    edits: list[dict]
    contradictions: list[str]
    missing_information: list[str]
    synthesis: str
    errors: list[str]
