"""Runtime configuration, loaded from environment variables (and an optional
local .env file). No third-party config library needed."""

import os
from dataclasses import dataclass


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


@dataclass
class Settings:
    # OpenAI-compatible endpoints. If openai_api_key is empty, the service
    # runs fully offline: local hashing embeddings + extractive answers.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Qdrant connection. If qdrant_url is set (e.g. http://qdrant:6333 in
    # Docker Compose), the app talks to a Qdrant server; otherwise it runs
    # in local embedded mode, persisted under qdrant_path.
    qdrant_url: str = ""
    qdrant_path: str = "./data/qdrant"

    # Retrieval defaults.
    top_k: int = 4
    chunk_size: int = 600
    chunk_overlap: int = 120
    # Hybrid retrieval: fuse Qdrant vector search with BM25 keyword search
    # via Reciprocal Rank Fusion (same scheme as eaap-agent-platform).
    # Off by default; can also be enabled per chat request.
    hybrid_retrieval: bool = False
    # Multi-query retrieval: expand one question into up to 3 variants
    # (LLM rephrasings when a key is configured, otherwise a keyword-only
    # variant) and fuse the per-variant rankings with RRF. Off by
    # default; can also be enabled per chat request.
    multi_query_retrieval: bool = False
    # Multi-turn chat history: keep the last N turns per tenant in
    # memory and include them in the LLM prompt, so follow-up questions
    # ("and what about the second one?") resolve against earlier turns.
    # On by default; the offline extractive answer ignores history.
    chat_history_enabled: bool = True
    chat_history_turns: int = 4
    # Near-duplicate suppression at ingestion: skip a new chunk that
    # duplicates one already in the tenant's collection (exact hash, or
    # TF-cosine at/above dedup_threshold). Off by default; an upload can
    # override it per request with ?dedupe=true/false.
    dedupe_on_ingest: bool = False
    dedup_threshold: float = 0.9

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        return cls(
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            openai_base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            ),
            chat_model=os.environ.get("CHAT_MODEL", "gpt-4o-mini"),
            embedding_model=os.environ.get(
                "EMBEDDING_MODEL", "text-embedding-3-small"
            ),
            qdrant_url=os.environ.get("QDRANT_URL", ""),
            qdrant_path=os.environ.get("QDRANT_PATH", "./data/qdrant"),
            top_k=int(os.environ.get("TOP_K", "4")),
            chunk_size=int(os.environ.get("CHUNK_SIZE", "600")),
            chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "120")),
            hybrid_retrieval=os.environ.get("HYBRID_RETRIEVAL", "").lower()
            in ("1", "true", "yes"),
            multi_query_retrieval=os.environ.get(
                "MULTI_QUERY_RETRIEVAL", ""
            ).lower()
            in ("1", "true", "yes"),
            # Default-on flag: unset/empty means on; only an explicit
            # 0/false/no turns history off.
            chat_history_enabled=_env_flag("CHAT_HISTORY_ENABLED", True),
            chat_history_turns=int(os.environ.get("CHAT_HISTORY_TURNS", "4")),
            dedupe_on_ingest=os.environ.get("DEDUPE_ON_INGEST", "").lower()
            in ("1", "true", "yes"),
            dedup_threshold=float(os.environ.get("DEDUP_THRESHOLD", "0.9")),
        )


def _env_flag(name: str, default: bool) -> bool:
    """Parse an on/off env flag; unset or empty returns ``default``."""
    raw = os.environ.get(name, "")
    if raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes")


settings = Settings.from_env()
