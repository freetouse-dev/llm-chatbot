"""Google Gemini LLM integration built on top of LangChain."""

from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.core import settings

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant in an LLM Memory Learning Chatbot."
)


class MissingApiKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing from environment configuration."""


def get_chat_model(temperature: float | None = None) -> ChatGoogleGenerativeAI:
    """Create a configured Google Gemini chat model instance.

    Args:
        temperature: Optional sampling temperature. Omit to use model defaults
            (recommended for models like gemini-3.5-flash-lite that fix sampling).

    Returns:
        A ``ChatGoogleGenerativeAI`` client ready for invocation.

    Raises:
        MissingApiKeyError: If ``settings.gemini_api_key`` is blank.
    """
    if not settings.gemini_api_key.strip():
        raise MissingApiKeyError(
            "GEMINI_API_KEY is not set. Add it to backend/.env before calling Gemini."
        )
    kwargs: dict[str, Any] = {
        "model": settings.gemini_chat_model,
        "google_api_key": settings.gemini_api_key,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """Create a configured Google Gemini embedding client for pgvector storage."""
    if not settings.gemini_api_key.strip():
        raise MissingApiKeyError(
            "GEMINI_API_KEY is not set. Add it to backend/.env before calling Gemini."
        )
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.gemini_api_key,
        output_dimensionality=settings.gemini_embedding_dim,
    )


def extract_text_content(content: Any) -> str:
    """Normalize LangChain message content into a plain text string.

    Gemini responses may arrive either as a single string or as a list of
    structured content blocks such as ``[{"type": "text", "text": "..."}]``.
    """
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def extract_usage_metadata(response: BaseMessage) -> dict[str, int] | None:
    """Extract input, output, and total token counts from an AIMessage."""
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None
    result: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        val = usage.get(key)
        if isinstance(val, int):
            result[key] = val
    return result or None


def generate_stateless_reply(
    user_message: str,
    system_prompt: str | None = None,
    llm: ChatGoogleGenerativeAI | None = None,
) -> tuple[str, dict[str, int] | None]:
    """Send a single stateless turn (no prior conversation history) to Gemini.

    Args:
        user_message: Current prompt text from the user.
        system_prompt: Optional override for the assistant system instruction.
        llm: Optional pre-built or mocked chat model instance.

    Returns:
        A tuple of ``(reply_text, token_usage)``.
    """
    model = llm or get_chat_model()
    messages = [
        SystemMessage(content=system_prompt or DEFAULT_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    response = model.invoke(messages)
    reply_text = extract_text_content(response.content)
    usage = extract_usage_metadata(response)
    return reply_text, usage


__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "MissingApiKeyError",
    "extract_text_content",
    "extract_usage_metadata",
    "generate_stateless_reply",
    "get_chat_model",
    "get_embedding_model",
]
