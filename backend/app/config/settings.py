"""Environment-based application configuration."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    mock_api_base_url: str = "https://lab-10000-6-3036-svc50-27zuw5t5ra-lm.a.run.app"
    mock_api_fallback_url: str = (
        "https://mock-apis.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com"
    )

    calendar_bearer_token: str = "mock-token"

    data_dir: str = "data"
    rag_index_dir: str = "data/rag"

    max_retries: int = 3
    request_timeout_seconds: float = 30.0
    llm_temperature: float = 0.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
