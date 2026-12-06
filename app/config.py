"""Typed settings for the app, read once from the environment and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

from ai_qe_core.models import EmbeddingProvider, Provider
from pydantic import AliasChoices, Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.domain.permissions import DemoUser, Role

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_PROJECT_KEY = r"^[A-Z][A-Z0-9]{1,9}$"

# Used when APP_CHAT_MODEL / APP_EMBEDDING_MODEL are empty. No OpenAI chat default: name it.
DEFAULT_CHAT_MODELS: dict[str, str] = {
    "ollama": "qwen2.5:14b-instruct",
    "anthropic": "claude-opus-5-5",
}
DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "ollama": "nomic-embed-text",
    "openai": "text-embedding-3-small",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # .env.local (gitignored too) overrides .env: personal keys stay out of the shared file
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"),
        env_prefix="APP_",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    # Models: chat and embeddings choose their provider separately (Anthropic has no
    # embeddings). An empty model name means the provider's default above.
    llm_provider: Provider = "ollama"
    chat_model: str = ""  # filled per provider by _default_models
    embedding_provider: EmbeddingProvider = "ollama"
    embedding_model: str = ""
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    request_timeout_s: float = Field(default=60.0, gt=0)
    # The vendors' own variable names work too (APP_ prefix optional).
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("APP_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    )

    # Sources
    source_mode: Literal["recorded", "live"] = "recorded"
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    data_dir: Path = PROJECT_ROOT / ".data"
    jira_project_key: str = Field(default="KAN", pattern=_PROJECT_KEY)
    confluence_space_key: str = Field(default="SF", pattern=_PROJECT_KEY)
    seed_label: str = "shopflow-seed"
    atlassian_max_pages: int = Field(
        default=20, ge=1
    )  # per run: a runaway loop can't hammer the API

    # Index (D3: one collection for every source type)
    chroma_dir: Path = PROJECT_ROOT / ".chroma"
    collection_name: str = Field(
        default="shopflow", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$"
    )

    # Retrieval (Step 4)
    retrieval_fetch_k: int = Field(default=20, ge=5, le=100)  # candidates per arm and for rerank
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # fastembed ONNX cross-encoder (D4)

    # MCP server + approvals (Step 5)
    # APP_DEMO_USERS='{"<token>": {"user": "alice", "role": "qa"}}' — HTTP callers; secret.
    demo_users: dict[str, DemoUser] = Field(default_factory=dict, repr=False, exclude=True)
    mcp_user: str = "local-qa"  # stdio: the person who launched the server…
    mcp_role: Role = Role.QA  # …and their role (chosen at launch, not by the model)
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8765, ge=1024, le=65535)
    approval_ttl_s: int = Field(default=3600, ge=60, le=86_400)

    # Agent + API + UI (Step 6)
    ollama_num_ctx: int = Field(default=16_384, ge=2048, le=131_072)  # Ollama truncates silently
    prompt_version: str = Field(default="v4", pattern=r"^v\d+$")
    prompt_vars: dict[str, str] = Field(
        default_factory=dict
    )  # APP_PROMPT_VARS='{"answer_style": "detailed"}'
    retrieval_k: int = Field(default=6, ge=1, le=20)  # chunks per search_knowledge call
    agent_recursion_limit: int = Field(default=16, ge=4, le=50)  # graph steps per turn

    # Test scenario generation + coverage (Step 7)
    scenario_prompt_version: str = Field(default="v2", pattern=r"^v\d+$")
    scenario_k: int = Field(default=8, ge=2, le=20)  # evidence chunks per generation
    # cosine (nomic-embed-text) for "this scenario is that test case": calibrated on REQ-REF-001
    # (true matches 0.959-0.961, closest non-match 0.945). Step 8 measures it on more data.
    coverage_threshold: float = Field(default=0.95, ge=0.0, le=1.0)

    # Langfuse tracing (Step 9): off by default; on needs both keys (validator below).
    tracing_enabled: bool = False
    tracing_environment: str = Field(default="development", pattern=r"^[a-z0-9_-]{1,40}$")
    tracing_tags: list[str] = []  # e.g. APP_TRACING_TAGS='["eval"]'
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL"
    )

    # Atlassian Cloud: the vendor's names, no APP_ prefix (validation_alias bypasses it).
    atlassian_site: HttpUrl | None = Field(default=None, validation_alias="ATLASSIAN_SITE")
    atlassian_email: str | None = Field(default=None, validation_alias="ATLASSIAN_EMAIL")
    atlassian_api_token: SecretStr | None = Field(
        default=None, validation_alias="ATLASSIAN_API_TOKEN"
    )

    @model_validator(mode="before")
    @classmethod
    def _default_models(cls, data: Any) -> Any:
        """Fill an empty APP_CHAT_MODEL / APP_EMBEDDING_MODEL from the chosen provider."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        chat_provider = str(data.get("llm_provider", "ollama"))
        if not data.get("chat_model"):
            if chat_provider == "openai":
                raise ValueError("APP_LLM_PROVIDER=openai requires APP_CHAT_MODEL")
            if chat_provider in DEFAULT_CHAT_MODELS:
                data["chat_model"] = DEFAULT_CHAT_MODELS[chat_provider]
        embedding_provider = str(data.get("embedding_provider", "ollama"))
        if not data.get("embedding_model") and embedding_provider in DEFAULT_EMBEDDING_MODELS:
            data["embedding_model"] = DEFAULT_EMBEDDING_MODELS[embedding_provider]
        return data  # unknown providers fall through to the Literal check

    @model_validator(mode="after")
    def _hosted_providers_need_keys(self) -> Self:
        used = {f"APP_LLM_PROVIDER={self.llm_provider}": self.llm_provider}
        used[f"APP_EMBEDDING_PROVIDER={self.embedding_provider}"] = self.embedding_provider
        for setting, provider in used.items():
            if provider == "openai" and self.openai_api_key is None:
                raise ValueError(f"{setting} requires OPENAI_API_KEY")
            if provider == "anthropic" and self.anthropic_api_key is None:
                raise ValueError(f"{setting} requires ANTHROPIC_API_KEY")
        return self

    @model_validator(mode="after")
    def _tracing_needs_keys(self) -> Self:
        if self.tracing_enabled and not (self.langfuse_public_key and self.langfuse_secret_key):
            raise ValueError(
                "APP_TRACING_ENABLED=true requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"
            )
        return self

    @model_validator(mode="after")
    def _live_needs_atlassian(self) -> Self:
        if self.source_mode != "live":
            return self
        if not (self.atlassian_site and self.atlassian_email and self.atlassian_api_token):
            raise ValueError(
                "APP_SOURCE_MODE=live requires ATLASSIAN_SITE, ATLASSIAN_EMAIL "
                "and ATLASSIAN_API_TOKEN"
            )
        host = self.atlassian_site.host or ""
        if self.atlassian_site.scheme != "https" or not host.endswith(".atlassian.net"):
            raise ValueError("ATLASSIAN_SITE must be https://<site>.atlassian.net")
        return self

    @property
    def embedding_id(self) -> str:
        """Which model built the vectors: an index must never mix two of them."""
        return f"{self.embedding_provider}:{self.embedding_model}"

    @property
    def requirements_dir(self) -> Path:
        return self.knowledge_dir / "requirements"

    @property
    def test_cases_csv(self) -> Path:
        return self.knowledge_dir / "tests" / "test_cases.csv"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def approvals_db(self) -> Path:
        return self.data_dir / "approvals.db"  # pending approvals + audit log

    @property
    def jira_outbox(self) -> Path:
        return self.data_dir / "jira-outbox.jsonl"  # recorded mode: "writes" land here

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"  # downloaded reranker weights (git-ignored)


@lru_cache
def get_settings() -> Settings:
    return Settings()
