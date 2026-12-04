"""LangGraph multi-agent workflow with conditional web-search routing."""

from langgraph.graph import END, StateGraph

from src.agents.correction_agent import run_correction_agent
from src.agents.search_agent import run_search_agent
from src.agents.subject_agent import run_subject_agent
from src.state import AgentState


def _route_after_subject(state: AgentState) -> str:
    """Route to web search only when the Subject Agent (or user override) requests it."""
    if state.get("needs_web_search"):
        return "search_agent"
    return "correction_agent"


def build_doc_graph():
    """Compile and return the DocAgent LangGraph pipeline."""
    workflow = StateGraph(AgentState)

    workflow.add_node("subject_agent", run_subject_agent)
    workflow.add_node("search_agent", run_search_agent)
    workflow.add_node("correction_agent", run_correction_agent)

    workflow.set_entry_point("subject_agent")
    workflow.add_conditional_edges(
        "subject_agent",
        _route_after_subject,
        {
            "search_agent": "search_agent",
            "correction_agent": "correction_agent",
        },
    )
    workflow.add_edge("search_agent", "correction_agent")
    workflow.add_edge("correction_agent", END)

    return workflow.compile()
