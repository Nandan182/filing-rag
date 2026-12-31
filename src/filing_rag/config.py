"""Validated runtime configuration for filing-rag (secrets from env only)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
)
DEFAULT_GEMINI_TIMEOUT_SECONDS = 90
DEFAULT_MIN_VECTOR_SIMILARITY = 0.50
DEFAULT_ANSWER_TOP_PAGES = 5
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
DEFAULT_RERANKER_MAX_TOKENS = 512
DEFAULT_RERANKER_WINDOW_OVERLAP = 64
DEFAULT_RERANKER_CANDIDATES = 30
DEFAULT_MAX_MODEL_TOKENS = 512
DEFAULT_CHUNK_CONTENT_TOKENS = 448
DEFAULT_CHUNK_OVERLAP_TOKENS = 64
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATE_PAGES = 100
DEFAULT_SEED = 42
DEFAULT_TARGET_TUNE = 50
DEFAULT_DATA_DIR = Path("data")
DEFAULT_FINANCEBENCH_REPO = "patronus-ai/financebench"

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB per PDF
MAX_TOTAL_DOWNLOAD_BYTES = 300 * 1024 * 1024  # 300 MB total download cap
MAX_JSONL_BYTES = 10 * 1024 * 1024  # 10 MB metadata JSONL cap
MAX_PDF_PAGES = 1000
MAX_PAGE_TEXT_CHARS = 200_000
MAX_PARSE_SECONDS = 60.0
LOW_TEXT_CHAR_THRESHOLD = 50
MAX_QUERY_CHARS = 2_000
MAX_DB_BYTES = 700_000_000  # 700 MB safety stop under Neon 1 GB free tier

_SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

ALLOWED_LOCAL_DB_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


class ConfigError(ValueError):
    """Raised when configuration or secrets are missing or unsafe."""


def validate_database_url(url: str) -> str:
    """Validate Postgres URL scheme and require SSL for remote hosts (never echoes secret)."""
    cleaned = url.strip()
    if not cleaned:
        raise ConfigError("DATABASE_URL is not set.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("postgresql", "postgres"):
        raise ConfigError("DATABASE_URL must use postgresql:// or postgres:// scheme.")
    if not parsed.hostname:
        raise ConfigError("DATABASE_URL must include a hostname.")
    if parsed.hostname.lower() not in ALLOWED_LOCAL_DB_HOSTS:
        sslmodes = [v.lower() for v in parse_qs(parsed.query).get("sslmode", [])]
        if not sslmodes or sslmodes[0] not in ("require", "verify-ca", "verify-full"):
            raise ConfigError(
                "Remote DATABASE_URL must enforce SSL (sslmode=require, verify-ca, or verify-full)."
            )
    return cleaned


def validate_model_order(models: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Validate and deduplicate ordered Gemini model identifiers while preserving order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in models:
        name = raw.strip()
        if not name or not _MODEL_NAME_RE.fullmatch(name):
            raise ConfigError(f"Invalid model name: {raw!r}")
        if name not in seen:
            seen.add(name)
            cleaned.append(name)
    if not cleaned:
        raise ConfigError("At least one Gemini model must be configured.")
    return tuple(cleaned)


@dataclass(frozen=True)
class Config:
    """Immutable configuration; secrets are hidden from repr."""

    database_url: str = field(default="", repr=False)
    database_readonly_url: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    sec_user_agent: str = field(default="", repr=False)
    data_dir: Path = DEFAULT_DATA_DIR
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    max_model_tokens: int = DEFAULT_MAX_MODEL_TOKENS
    chunk_content_tokens: int = DEFAULT_CHUNK_CONTENT_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    rrf_k: int = DEFAULT_RRF_K
    candidate_pages: int = DEFAULT_CANDIDATE_PAGES
    gemini_models: tuple[str, ...] = DEFAULT_GEMINI_MODELS
    gemini_timeout_seconds: int = DEFAULT_GEMINI_TIMEOUT_SECONDS
    min_vector_similarity: float = DEFAULT_MIN_VECTOR_SIMILARITY

    def __post_init__(self) -> None:
        if not _SHA1_HEX_RE.fullmatch(self.embedding_revision):
            raise ConfigError(
                "embedding_revision must be a pinned 40-char lowercase hex commit SHA."
            )
        if self.embedding_dim <= 0:
            raise ConfigError("embedding_dim must be positive.")
        if self.chunk_content_tokens <= 0 or self.chunk_content_tokens >= self.max_model_tokens:
            raise ConfigError("chunk_content_tokens must be in (0, max_model_tokens).")
        if self.chunk_overlap_tokens < 0 or self.chunk_overlap_tokens >= self.chunk_content_tokens:
            raise ConfigError("chunk_overlap_tokens must be in [0, chunk_content_tokens).")
        if self.rrf_k <= 0:
            raise ConfigError("rrf_k must be positive.")
        if self.candidate_pages <= 0:
            raise ConfigError("candidate_pages must be positive.")
        object.__setattr__(self, "gemini_models", validate_model_order(self.gemini_models))
        if self.gemini_timeout_seconds <= 0:
            raise ConfigError("gemini_timeout_seconds must be positive.")
        if not (0.0 <= self.min_vector_similarity <= 1.0):
            raise ConfigError("min_vector_similarity must be in [0.0, 1.0].")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = True,
        require_db: bool = False,
        require_readonly_db: bool = False,
        require_gemini: bool = False,
    ) -> Config:
        if env is None and load_dotenv_file:
            load_dotenv(override=False)
        source = os.environ if env is None else env
        db_url = source.get("DATABASE_URL", "").strip()
        if require_db:
            db_url = validate_database_url(db_url)
        else:
            db_url = ""
        db_ro_url = source.get("DATABASE_READONLY_URL", "").strip()
        if require_readonly_db:
            if not db_ro_url:
                raise ConfigError("DATABASE_READONLY_URL is not set.")
            db_ro_url = validate_database_url(db_ro_url)
        else:
            db_ro_url = ""
        gemini_key = source.get("GEMINI_API_KEY", "").strip()
        if require_gemini and not gemini_key:
            raise ConfigError("GEMINI_API_KEY is not set.")
        raw_order = source.get("GEMINI_MODEL_ORDER", "").strip()
        if raw_order:
            gemini_models = validate_model_order(raw_order.split(","))
        else:
            m1 = source.get("GEMINI_MODEL", "").strip()
            m2 = source.get("GEMINI_FALLBACK_MODEL", "").strip()
            m3 = source.get("GEMINI_LAST_RESORT_MODEL", "").strip()
            configured = [m for m in (m1, m2, m3) if m]
            gemini_models = (
                validate_model_order(configured) if configured else DEFAULT_GEMINI_MODELS
            )
        raw_timeout = source.get("GEMINI_TIMEOUT_SECONDS", "").strip()
        timeout_s = int(raw_timeout) if raw_timeout else DEFAULT_GEMINI_TIMEOUT_SECONDS
        raw_min_sim = source.get("MIN_VECTOR_SIMILARITY", "").strip()
        min_sim = float(raw_min_sim) if raw_min_sim else DEFAULT_MIN_VECTOR_SIMILARITY
        data_dir = Path(source.get("FILING_RAG_DATA_DIR", str(DEFAULT_DATA_DIR)))
        return cls(
            database_url=db_url,
            database_readonly_url=db_ro_url,
            gemini_api_key=gemini_key,
            sec_user_agent=source.get("SEC_USER_AGENT", "").strip(),
            data_dir=data_dir,
            embedding_model=source.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
            or DEFAULT_EMBEDDING_MODEL,
            embedding_revision=source.get("EMBEDDING_REVISION", DEFAULT_EMBEDDING_REVISION).strip()
            or DEFAULT_EMBEDDING_REVISION,
            gemini_models=gemini_models,
            gemini_timeout_seconds=timeout_s,
            min_vector_similarity=min_sim,
        )
