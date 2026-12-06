"""Map the app's Settings onto ai-qe-core's provider-agnostic factory."""

from ai_qe_core.models import ModelConfig, Provider, make_chat_model, make_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from app.config import Settings, get_settings


def _api_key(settings: Settings, provider: Provider) -> str | None:
    secret = {"openai": settings.openai_api_key, "anthropic": settings.anthropic_api_key}.get(
        provider
    )
    return secret.get_secret_value() if secret else None  # the only place keys are unwrapped


def _config(settings: Settings, provider: Provider, model: str) -> ModelConfig:
    return ModelConfig(
        model=model,
        provider=provider,
        base_url=settings.ollama_base_url if provider == "ollama" else None,
        api_key=_api_key(settings, provider),
        temperature=settings.temperature,
        timeout_s=settings.request_timeout_s,
    )


def chat_config(settings: Settings) -> ModelConfig:
    return _config(settings, settings.llm_provider, settings.chat_model)


def embeddings_config(settings: Settings) -> ModelConfig:
    return _config(settings, settings.embedding_provider, settings.embedding_model)


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    model = make_chat_model(chat_config(s))
    if isinstance(model, ChatOllama):
        # Ollama's default window is 2-4k tokens and it drops the overflow without an error:
        # the system prompt + 8 tool schemas + evidence would lose the instructions.
        model = model.model_copy(update={"num_ctx": s.ollama_num_ctx})
    return model


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    return make_embeddings(embeddings_config(settings or get_settings()))
