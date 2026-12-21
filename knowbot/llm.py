"""Gemini chat model."""
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from knowbot.config import GEMINI_FALLBACK_MODEL, GEMINI_MODEL


def load_model(
    name: str, api_key: str, max_retries: int = 1, timeout: int = 30
) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI  # slow import

    return ChatGoogleGenerativeAI(
        model=name, google_api_key=api_key, max_retries=max_retries, timeout=timeout
    )


def load_llm(api_key: str) -> Runnable:
    """The main model, falling back to a second one if a request fails."""
    # A short timeout, so an overloaded main model does not stall the chat.
    return load_model(GEMINI_MODEL, api_key, timeout=15).with_fallbacks(
        [load_model(GEMINI_FALLBACK_MODEL, api_key)]
    )
