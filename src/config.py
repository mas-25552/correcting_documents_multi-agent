"""Configuration and LLM factory helpers."""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

AVAILABLE_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]


def resolve_api_key(ui_key: str | None, env_var: str) -> str:
    """Return a trimmed API key from the UI input or fall back to environment variables."""
    if ui_key and ui_key.strip():
        return ui_key.strip()
    return os.getenv(env_var, "").strip()


def get_llm(
    groq_api_key: str,
    model_name: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 8192,
) -> ChatGroq:
    """Instantiate a ChatGroq client with the given API key and model."""
    if not groq_api_key:
        raise ValueError("Missing GROQ_API_KEY. Provide it in the sidebar or .env file.")
    return ChatGroq(
        api_key=groq_api_key,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
