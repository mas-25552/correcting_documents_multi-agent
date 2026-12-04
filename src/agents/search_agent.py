"""Search Web Agent: gathers external reference facts via Tavily Search API."""

from tavily import TavilyClient

from src.state import AgentState, SearchResultItem


def run_search_agent(state: AgentState) -> dict:
    """Run Tavily web searches for the queries produced by the Subject Agent."""
    tavily_key = state.get("tavily_api_key", "").strip()
    classification = state.get("classification", {})
    queries = classification.get("search_queries") or [classification.get("subject", "")]
    queries = [q for q in queries if q and q.strip()][:3]

    if not tavily_key:
        errors = list(state.get("errors", []))
        errors.append(
            "Web search was requested, but TAVILY_API_KEY is missing. Proceeding without web verification."
        )
        return {"web_findings": [], "web_summary": "", "errors": errors}

    if not queries:
        return {"web_findings": [], "web_summary": ""}

    client = TavilyClient(api_key=tavily_key)
    findings: list[dict] = []
    summary_blocks: list[str] = []

    for query in queries:
        try:
            resp = client.search(query=query, max_results=3, search_depth="basic")
            for item in resp.get("results", []):
                entry = SearchResultItem(
                    query=query,
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("content", "")[:600],
                )
                findings.append(entry.model_dump())
                summary_blocks.append(
                    f"- [{entry.title}]({entry.url}) (query: {query}): {entry.content}"
                )
        except Exception as exc:
            errors = list(state.get("errors", []))
            errors.append(f"Tavily search error for '{query}': {exc}")
            return {
                "web_findings": findings,
                "web_summary": "\n".join(summary_blocks),
                "errors": errors,
            }

    return {
        "web_findings": findings,
        "web_summary": "\n".join(summary_blocks),
    }
