import pytest
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from pytest_mock import MockerFixture

from app.config import Settings
from app.llm import chat_config, embeddings_config, get_chat_model, get_embeddings


def test_defaults_are_local_ollama_for_both() -> None:
    s = Settings()
    chat, emb = get_chat_model(s), get_embeddings(s)
    assert isinstance(chat, ChatOllama) and chat.model == "qwen2.5:14b-instruct"
    assert isinstance(emb, OllamaEmbeddings) and emb.model == "nomic-embed-text"
    assert chat.base_url == emb.base_url == "http://localhost:11434"


def test_models_and_ollama_url_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_CHAT_MODEL", "llama3.1:8b")
    monkeypatch.setenv("APP_EMBEDDING_MODEL", "mxbai-embed-large")
    monkeypatch.setenv("APP_OLLAMA_BASE_URL", "http://gpu-box:11434")
    s = Settings()
    assert chat_config(s).model == "llama3.1:8b"
    assert embeddings_config(s).model == "mxbai-embed-large"
    assert get_embeddings(s).base_url == "http://gpu-box:11434"  # type: ignore[attr-defined]


def test_anthropic_chat_with_ollama_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    s = Settings()
    chat = get_chat_model(s)
    assert isinstance(chat, ChatAnthropic) and chat.model == "claude-opus-5-5"
    assert chat.anthropic_api_key.get_secret_value() == "sk-ant-dummy"
    assert isinstance(get_embeddings(s), OllamaEmbeddings)  # embeddings stay local
    assert chat_config(s).base_url is None
    assert "sk-ant-dummy" not in repr(chat_config(s)) and "sk-ant-dummy" not in repr(s)


def test_openai_for_both(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "openai")
    monkeypatch.setenv("APP_CHAT_MODEL", "gpt-test")
    monkeypatch.setenv("APP_EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    s = Settings()
    # ChatOpenAI probes OS socket options when constructed (blocked here): ai-qe-core's own
    # tests build it; this test checks what the app hands to the factory.
    factory = mocker.patch("app.llm.make_chat_model", autospec=True)
    get_chat_model(s)
    [config] = factory.call_args.args
    assert (config.provider, config.model, config.api_key) == ("openai", "gpt-test", "sk-dummy")
    emb = get_embeddings(s)
    assert isinstance(emb, OpenAIEmbeddings) and emb.model == "text-embedding-3-small"
    assert embeddings_config(s).api_key == "sk-dummy"


def test_each_provider_gets_only_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-dummy")
    s = Settings()
    assert chat_config(s).api_key == "sk-ant-dummy"
    assert embeddings_config(s).api_key is None  # ollama embeddings: no key sent anywhere


def test_ollama_gets_an_explicit_context_window() -> None:
    """Ollama silently truncates prompts beyond its small default window (measured: 2k)."""
    from langchain_ollama import ChatOllama

    from app.config import Settings
    from app.llm import get_chat_model

    model = get_chat_model(Settings(ollama_num_ctx=32_768))
    assert isinstance(model, ChatOllama) and model.num_ctx == 32_768
