"""
backend/shared/config.py
========================
Application configuration.

Change: Consolidated database (Postgres via pgembed) replaces the old
        SQLite + Qdrant + Weaviate trio -- see DatabaseSettings and
        RetrievalSettings below.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import tomllib
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseModel):
    name: str = "PAEKA"
    version: str = "0.11.3"
    description: str = "Personal AI Engineering & Knowledge Assistant"
    debug: bool = False


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False


class LLMSettings(BaseModel):
    # "ollama"    (default - install from https://ollama.com/download/windows)
    # "llama_cpp" (legacy - native binary, more config required)
    # "sglang"    (multi-GPU deployments)
    provider: str = "ollama"

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"

    model: str = "paeka-qwen"
    model_path: str = ""

    # Whether `model` can actually consume image content parts. Left False
    # for a text-only GGUF such as Qwen3.5-9B: image parts are then
    # replaced with a text placeholder at the proxy boundary rather than
    # forwarded to a model that cannot read them. See
    # backend/api/routes/openai_compat.py:_flatten_content.
    vision_enabled: bool = False

    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.8
    stream: bool = True
    request_timeout: int = 180

    # Approximate context window (in tokens) for `model`, i.e. Ollama's
    # `num_ctx`. Check your Modelfile (`ollama show paeka-qwen --modelfile`)
    # for the actual configured value -- Ollama silently defaults to a much
    # smaller window (commonly 2048-4096) if a custom model doesn't set
    # `PARAMETER num_ctx` explicitly, so don't assume this default is right
    # for your setup. Used only to derive a safe SummarizationMiddleware
    # trigger threshold (see backend/agent/deep_orchestrator.py's
    # _build_summarization_middleware()) -- getting this wrong doesn't
    # crash anything, it just makes summarization trigger too early (extra
    # summarization calls) or too late (risk of hitting the model's real
    # context limit first).
    context_window: int = 8192

    system_prompt: str = "You are PAEKA, a helpful AI assistant."


class ModelSettings(BaseModel):
    models_dir: str = "models"
    auto_scan: bool = True


class DatabaseSettings(BaseModel):
    """
    [MIGRATION] Single consolidated Postgres instance (via pgembed) replaces
    the old trio of SQLite (chat/docs/kg) + Qdrant (vectors) + the dead
    weaviate_store.py. pg_data_dir is the pgembed-managed PGDATA directory
    -- it's created and initdb'd automatically on first connect if it
    doesn't exist yet (see backend/shared/database.py). No server install,
    no separate process to start.

    embed_dim must match the embedder's output dimension (bge-m3 = 1024,
    see RetrievalSettings.embed_model) -- it's needed up front because
    pgvector column types are fixed-width. Database.ensure_vector_schema()
    is called once at startup with the embedder's actual .dim, so this
    field only matters if you change embedding models later and need the
    column recreated to match.
    """
    pg_data_dir: str = "database/pg"
    pg_database: str = "paeka"
    embed_dim: int = 1024


class MemorySettings(BaseModel):
    enabled: bool = True
    max_session_messages: int = 50
    summary_threshold: int = 20
    global_memory_limit: int = 10


class RetrievalSettings(BaseModel):
    enabled: bool = False

    # [MIGRATION] qdrant_url / weaviate_url removed -- vectors now live in
    # the app's own Postgres instance (backend/retrieval/pg_store.py),
    # there's no separate vector service URL to configure.

    embed_model: str = "BAAI/bge-m3"
    embed_device: str = "cpu"
    reranker_model: str = "BAAI/bge-reranker-large"
    reranker_device: str = "cpu"

    top_k: int = 20
    rerank_top_n: int = 5
    hybrid_alpha: float = 0.75

    # 1600 chars ~ 400 tokens for bge-m3 (512-token limit)
    chunk_size: int = 1600
    chunk_overlap: int = 200

    max_hops: int = 2


class IngestionSettings(BaseModel):
    default_parser: str = "auto"
    max_file_bytes: int = 104_857_600
    supported_types: list[str] = Field(default_factory=lambda: [
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "text/plain",
        "text/markdown",
        "text/html",
    ])
    versioning_enabled: bool = True
    dedup_threshold: float = 0.97


class KnowledgeGraphSettings(BaseModel):
    enabled: bool = False
    db_path: str = "database/sqlite/knowledge_graph.db"  # unused -- KG tables live in the shared SQLite db (shared/database.py), kept for back-compat with any existing settings.toml overrides
    extraction_batch_size: int = 5
    refinement_passes: list[str] = Field(default_factory=lambda: [
        "merge_duplicates", "prune_weak_edges", "validate_types"
    ])
    min_edge_confidence: float = 0.6
    entity_types: list[str] = Field(default_factory=lambda: [
        "Concept", "Algorithm", "Method", "Framework",
        "Person", "Organisation", "Dataset", "Paper",
        "Tool", "Language", "Variable", "Equation",
    ])
    relation_types: list[str] = Field(default_factory=lambda: [
        "IS_A", "PART_OF", "USES", "IMPLEMENTS", "EXTENDS",
        "DEFINED_IN", "RELATED_TO", "AUTHORED_BY", "CITES",
        "CONTRASTS_WITH", "DEPENDS_ON", "PRODUCES",
    ])
    # FalkorDB query layer (Cypher multi-hop traversal) -- SQLite above
    # stays the system of record; this is a derived, rebuildable view.
    falkor_enabled: bool = True
    falkor_db_path: str = "database/falkordb/paeka_kg.db"
    falkor_max_hops: int = 2


class IterationSettings(BaseModel):
    default_score_threshold: float = 0.85
    default_max_iterations: int = 4


class ToolCallingSettings(BaseModel):
    default_max_retries: int = 3
    default_max_iterations: int = 5


class SkillsSettings(BaseModel):
    enabled: bool = True
    skills_dir: str = "backend/skills/definitions"


class ToolsSettings(BaseModel):
    web_search_enabled: bool = False
    web_search_language: str = "en"
    web_search_max_results: int = 5


class SecuritySettings(BaseModel):
    content_scan_enabled: bool = True
    strict_mode: bool = False
    enabled: bool = False
    token: str = ""
    rate_limit_enabled: bool = False
    chat_rpm: int = 20
    upload_rpm: int = 10
    default_rpm: int = 120


class DeploymentSettings(BaseModel):
    mode: str = "development"
    domain: str = "localhost"

    @property
    def is_production(self) -> bool:
        return self.mode == "production"

    @property
    def is_lan_or_production(self) -> bool:
        return self.mode in ("lan", "production")


class LoggingSettings(BaseModel):
    level: str = "INFO"
    format: str = "console"


class WikiSettings(BaseModel):
    """
    "Wiki memory" -- a small maintainer agent periodically reads the
    ingested corpus + knowledge graph and writes a set of synthesized
    markdown pages the live orchestrator can consult, instead of (or
    alongside) chunk-level vector/graph retrieval at query time. See
    backend/knowledge/wiki_builder.py.

    v1 is manually triggered only (scripts/build_wiki.py) -- no
    ingestion-hook or scheduled auto-rebuild yet.
    """
    enabled: bool = True
    wiki_dir: str = "data/wiki"
    # Loose ceiling so a vague prompt doesn't sprawl into hundreds of
    # tiny pages -- the maintainer agent chooses its own topic
    # boundaries (see wiki_builder.py's system prompt) but is told this
    # budget up front.
    max_pages: int = 40
    # Caps the maintainer agent's own tool-call budget for one run
    # (LangGraph recursion_limit), so a confused agent can't loop
    # indefinitely re-reading documents.
    max_exploration_steps: int = 60


class ObsidianSettings(BaseModel):
    """
    Connects the deep orchestrator to an Obsidian vault via the community
    "Local REST API" plugin's built-in MCP server. See
    backend/mcp/obsidian_client.py's module docstring for the setup
    steps required in Obsidian itself -- this integration is disabled by
    default because it depends on that manual, per-machine setup.

    tool_names maps PAEKA's logical operation -> the actual MCP tool name
    your installed server exposes. Defaults match
    coddingtonbear/obsidian-local-rest-api's built-in server as of
    mid-2026; if a call fails with "tool not found", check your server's
    tool list (Obsidian: Settings -> Local REST API, or a `tools/list`
    call) and adjust here -- no code changes needed.
    """
    enabled: bool = False

    # INDEPENDENT of `enabled` above, which only gates the MCP tool bridge
    # used by the deep orchestrator. This flag controls whether the
    # OpenAI-compatible endpoint appends the `obsidian_vault` skill's
    # syntax primer to the system prompt when it detects Obsidian syntax in
    # the conversation. It needs no Obsidian-side setup at all, which is
    # why it defaults on: it is what lets an external vault reached through
    # a plugin (Vault Operator) get correct wikilink/frontmatter handling.
    inject_syntax_primer: bool = True

    mcp_url: str = "http://127.0.0.1:27123/mcp/"
    api_key: str = ""
    verify_tls: bool = True
    tool_names: dict[str, str] = Field(default_factory=lambda: {
        "search": "search",
        "read_note": "get_file_contents",
        "list_vault": "list_files_in_vault",
        "list_dir": "list_files_in_dir",
        "append_note": "append_content",
    })


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PAEKA_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app: AppSettings = Field(default_factory=AppSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    knowledge_graph: KnowledgeGraphSettings = Field(default_factory=KnowledgeGraphSettings)
    skills: SkillsSettings = Field(default_factory=SkillsSettings)
    tools: ToolsSettings = Field(default_factory=ToolsSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    deploy: DeploymentSettings = Field(default_factory=DeploymentSettings)
    iteration: IterationSettings = Field(default_factory=IterationSettings)
    tool_calling: ToolCallingSettings = Field(default_factory=ToolCallingSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    wiki: WikiSettings = Field(default_factory=WikiSettings)
    obsidian: ObsidianSettings = Field(default_factory=ObsidianSettings)

    deploy_mode: str = "development"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Default order is (init, env, dotenv, secrets) -- earlier wins.
        # That makes the TOML dict passed in via Settings(**raw) in
        # get_settings() unconditionally beat PAEKA_* env vars, since it
        # arrives as init kwargs. Env vars and .env are meant to override
        # the static TOML file, so they need to come first instead.
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    def model_post_init(self, __context: Any) -> None:
        if self.deploy_mode != "development" and self.deploy.mode == "development":
            object.__setattr__(self, "deploy",
                DeploymentSettings(mode=self.deploy_mode, domain=self.deploy.domain))


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


@lru_cache(maxsize=1)
def get_settings(config_path: str = "config/settings.toml") -> Settings:
    raw = _load_toml(Path(config_path))
    return Settings(**raw)
