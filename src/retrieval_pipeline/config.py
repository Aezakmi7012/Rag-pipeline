"""Configuration settings for the retrieval pipeline.

Values are loaded from a ``.env`` file (or real environment variables) via
:class:`pydantic_settings.BaseSettings`.  The search order is:

1. Variables already present in the shell environment (highest priority).
2. A ``.env`` file in the current working directory.

Instantiate :class:`PipelineConfig` once and pass it through the pipeline.

Key defaults tuned for mining annual-report CapEx extraction
------------------------------------------------------------
* ``chunk_size=1200``   — large enough to keep mine names and their CapEx
  values in the same chunk despite several intervening sentences.
* ``chunk_overlap=300`` — ensures values near a chunk boundary appear in
  both the preceding and following chunk.
* ``top_k=20``          — wide initial retrieval to cover all mine names
  and CapEx synonym variants before reranking narrows the set.
* ``top_n=10``          — retain the 10 most relevant chunks after reranking;
  enough for a 4-PDF multi-mine corpus without overflowing the LLM context.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineConfig(BaseSettings):
    """Centralised, environment-driven configuration for the pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = Field(default=1200, gt=0, description="Max chars per chunk.")
    chunk_overlap: int = Field(default=300, ge=0, description="Overlap between chunks.")

    # ── Models ───────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        min_length=1,
        description="HuggingFace bi-encoder model ID.",
    )
    reranker_model: str = Field(
      default="BAAI/bge-reranker-base",
        min_length=1,
        description="HuggingFace cross-encoder model ID.",
    )

    # ── Vector store ─────────────────────────────────────────────────────
    chroma_dir: str = Field(default="./chroma_db", min_length=1, description="Chroma persistence directory.")
    collection_name: str = Field(default="rag_collection", min_length=1, description="Chroma collection name.")

    # ── Retrieval ────────────────────────────────────────────────────────
    top_k: int = Field(default=20, gt=0, description="Bi-encoder candidate count per query.")
    top_n: int = Field(default=10, gt=0, description="Post-reranking result count.")
    device: str = Field(default="cpu", description="PyTorch device: 'cpu', 'cuda', or 'mps'.")

    # ── Groq LLM ─────────────────────────────────────────────────────────
    groq_api_key: str = Field(default="", description="Groq API key.")
    groq_model: str = Field(default="llama3-8b-8192", min_length=1, description="Groq model identifier.")
    llm_max_tokens: int = Field(default=2048, gt=0, description="Max tokens per LLM response.")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="LLM sampling temperature.")

    # ── Source ───────────────────────────────────────────────────────────
    pipeline_source: str = Field(
        default="./data",
        description="Default PDF directory. Set via PIPELINE_SOURCE in .env.",
    )

    # ── Tavily (agent mode web search) ───────────────────────────────────
    tavily_api_key: str = Field(default="", description="Tavily API key.")

    # ── SMTP (agent mode email) ──────────────────────────────────────────
    smtp_host: str = Field(default="", description="SMTP server hostname.")
    smtp_port: int = Field(default=587, description="SMTP server port.")
    smtp_user: str = Field(default="", description="SMTP username / sender address.")
    smtp_password: str = Field(default="", description="SMTP password.")

    # ── LangSmith tracing ────────────────────────────────────────────────
    langsmith_tracing: bool = Field(default=False, description="Enable LangSmith tracing.")
    langsmith_endpoint: str = Field(
        default="https://api.smith.langchain.com", description="LangSmith endpoint."
    )
    langsmith_api_key: str = Field(default="", description="LangSmith API key.")
    langsmith_project: str = Field(default="retrieval-pipeline", description="LangSmith project name.")

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_less_than_size(cls, v: int, info: object) -> int:
        """Ensure chunk_overlap is less than chunk_size."""
        chunk_size = getattr(info, "data", {}).get("chunk_size", 1200)
        if v >= chunk_size:
            msg = f"chunk_overlap ({v}) must be less than chunk_size ({chunk_size})."
            raise ValueError(msg)
        return v


# ---------------------------------------------------------------------------
# Module-level constants (backwards compatibility)
# ---------------------------------------------------------------------------

_defaults = PipelineConfig()

CHUNK_SIZE: int = _defaults.chunk_size
CHUNK_OVERLAP: int = _defaults.chunk_overlap
EMBEDDING_MODEL: str = _defaults.embedding_model
RERANKER_MODEL: str = _defaults.reranker_model
CHROMA_DIR: str = _defaults.chroma_dir
COLLECTION_NAME: str = _defaults.collection_name
TOP_K: int = _defaults.top_k
TOP_N: int = _defaults.top_n
DEVICE: str = _defaults.device