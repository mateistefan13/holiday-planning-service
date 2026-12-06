"""Config and LLM provider tests."""

from backend.app.config.settings import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.gemini_model == "gemini-3.5-flash-lite"
    assert s.max_retries == 3


def test_env_override(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-pro")
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    s = Settings(_env_file=None)
    assert s.gemini_model == "gemini-3.5-pro"
    assert s.gemini_api_key == "secret"


def test_missing_key_defaults_to_empty():
    s = Settings(_env_file=None)
    assert s.gemini_api_key == ""


def test_get_llm_passes_settings(monkeypatch):
    import backend.app.config.llm as llm_mod

    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", FakeChat)
    llm_mod._llm = None
    llm_mod._llm_key = None
    s = Settings(
        _env_file=None,
        gemini_model="gemini-3.5-pro",
        gemini_api_key="k",
        llm_temperature=0.0,
        max_retries=3,
        request_timeout_seconds=30.0,
    )
    llm_mod.get_llm(s)
    assert captured["model"] == "gemini-3.5-pro"
    assert captured["google_api_key"] == "k"
    assert captured["max_retries"] == 0
