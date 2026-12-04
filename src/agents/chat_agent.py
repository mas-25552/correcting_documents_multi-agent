"""Natural-language Chat Agent for targeted reformulations and document Q&A."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.config import DEFAULT_GROQ_MODEL, get_llm

CHAT_SYSTEM_PROMPT = """You are DocAgent, an intelligent document assistant.
You help the user understand, refine, and reformulate their document in natural language.
Always ground your answers in the provided document, analysis synthesis, and reference context.
If the user asks for a reformulation, provide the revised passage clearly so they can copy or apply it.
Respond in the same language the user writes in."""


def run_chat_turn(
    user_message: str,
    history: list[dict],
    document_text: str,
    synthesis: str,
    reference_context: str,
    groq_api_key: str,
    model_name: str = DEFAULT_GROQ_MODEL,
) -> str:
    """Execute one conversational turn with document context."""
    llm = get_llm(groq_api_key, model_name=model_name, temperature=0.2)

    context_block = f"### Current Document\n{document_text[:10000]}"
    if synthesis:
        context_block += f"\n\n### Analysis Synthesis\n{synthesis[:3000]}"
    if reference_context.strip():
        context_block += f"\n\n### Reference Context\n{reference_context[:3000]}"

    messages = [
        SystemMessage(content=f"{CHAT_SYSTEM_PROMPT}\n\n{context_block}"),
    ]
    for msg in history[-8:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    messages.append(HumanMessage(content=user_message))

    response = llm.invoke(messages)
    return str(response.content).strip()
