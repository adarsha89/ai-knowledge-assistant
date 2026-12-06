from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT, Settings, get_settings


def test_defaults_are_offline() -> None:
    s = Settings()
    assert s.source_mode == "recorded"
    assert s.atlassian_api_token is None
    assert s.knowledge_dir == PROJECT_ROOT / "knowledge"


def test_env_example_loads_with_all_values_empty() -> None:
    s = Settings(_env_file=PROJECT_ROOT / ".env.example")  # type: ignore[call-arg]
    assert s.source_mode == "recorded"  # inline "# recorded | live" comment is stripped
    assert (s.llm_provider, s.chat_model) == ("ollama", "qwen2.5:14b-instruct")
    assert (s.embedding_provider, s.embedding_model) == ("ollama", "nomic-embed-text")
    assert s.atlassian_site is None


def test_live_mode_requires_atlassian_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_SOURCE_MODE", "live")
    with pytest.raises(ValidationError, match="ATLASSIAN_API_TOKEN"):
        Settings()


@pytest.mark.parametrize("site", ["http://x.atlassian.net", "https://evil.example.com"])
def test_live_mode_rejects_non_atlassian_site(monkeypatch: pytest.MonkeyPatch, site: str) -> None:
    monkeypatch.setenv("APP_SOURCE_MODE", "live")
    monkeypatch.setenv("ATLASSIAN_SITE", site)
    monkeypatch.setenv("ATLASSIAN_EMAIL", "qa@example.com")
    monkeypatch.setenv("ATLASSIAN_API_TOKEN", "dummy-token")
    with pytest.raises(ValidationError, match="atlassian.net"):
        Settings()


def test_token_is_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_SOURCE_MODE", "live")
    monkeypatch.setenv("ATLASSIAN_SITE", "https://example.atlassian.net")
    monkeypatch.setenv("ATLASSIAN_EMAIL", "qa@example.com")
    monkeypatch.setenv("ATLASSIAN_API_TOKEN", "dummy-token")
    s = Settings()
    assert "dummy-token" not in repr(s) and "dummy-token" not in s.model_dump_json()
    assert s.atlassian_api_token is not None
    assert s.atlassian_api_token.get_secret_value() == "dummy-token"


def test_get_settings_is_cached_and_ignores_the_real_dotenv() -> None:
    assert Settings.model_config["env_file"] is None  # the autouse fixture switched it off
    assert get_settings() is get_settings()


@pytest.mark.parametrize(
    ("env", "chat", "embedding"),
    [
        ({}, "qwen2.5:14b-instruct", "ollama:nomic-embed-text"),
        (
            {"APP_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k"},
            "claude-opus-5-5",
            "ollama:nomic-embed-text",
        ),
        (
            {"APP_EMBEDDING_PROVIDER": "openai", "OPENAI_API_KEY": "k"},
            "qwen2.5:14b-instruct",
            "openai:text-embedding-3-small",
        ),
        (
            {"APP_CHAT_MODEL": "llama3.1:8b", "APP_EMBEDDING_MODEL": "mxbai-embed-large"},
            "llama3.1:8b",
            "ollama:mxbai-embed-large",
        ),
    ],
)
def test_models_default_per_provider(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], chat: str, embedding: str
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    s = Settings()
    assert (s.chat_model, s.embedding_id) == (chat, embedding)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"APP_LLM_PROVIDER": "anthropic"}, "LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY"),
        ({"APP_LLM_PROVIDER": "openai", "APP_CHAT_MODEL": "gpt-test"}, "requires OPENAI_API_KEY"),
        ({"APP_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k"}, "requires APP_CHAT_MODEL"),
        ({"APP_EMBEDDING_PROVIDER": "openai"}, "APP_EMBEDDING_PROVIDER=openai requires OPENAI"),
        ({"APP_EMBEDDING_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k"}, "embedding_provider"),
        ({"APP_LLM_PROVIDER": "mistral"}, "llm_provider"),
    ],
)
def test_bad_provider_settings_fail_at_startup(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], message: str
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError, match=message):
        Settings()


def test_anthropic_key_is_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    s = Settings()
    assert "sk-ant-dummy" not in repr(s) and "sk-ant-dummy" not in s.model_dump_json()


def test_env_local_overrides_env(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("APP_RETRIEVAL_K=4\nAPP_TRACING_ENVIRONMENT=shared\n")
    (tmp_path / ".env.local").write_text("APP_RETRIEVAL_K=7\n")
    s = Settings(_env_file=(tmp_path / ".env", tmp_path / ".env.local"))  # type: ignore[call-arg]
    assert (s.retrieval_k, s.tracing_environment) == (7, "shared")
