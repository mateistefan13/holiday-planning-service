"""Centralized LLM creation for the Gemini provider."""

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.app.config.settings import Settings, get_settings

_llm = None
_llm_key = None


def get_llm(settings: Settings | None = None) -> ChatGoogleGenerativeAI:
    global _llm, _llm_key
    settings = settings or get_settings()
    key = (settings.gemini_model, settings.gemini_api_key, settings.llm_temperature)
    if _llm is None or _llm_key != key:
        _llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=settings.llm_temperature,
            max_retries=0,
            timeout=settings.request_timeout_seconds,
        )
        _llm_key = key
    return _llm
