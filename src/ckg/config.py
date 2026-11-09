from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .common import git_author_name


def _git_user() -> str:
    """The person's name as git puts it on commits, the same source the hooks use."""
    return git_author_name() or os.environ.get("USER") or "unknown"


def _tokens(raw: str) -> dict[str, str]:
    """Parse CKG_API_TOKENS="alice:tok1,bob:tok2" into {token: person}."""
    out: dict[str, str] = {}
    for pair in raw.split(","):
        name, _, token = pair.strip().partition(":")
        if name and token:
            out[token] = name
    return out


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str = field(default_factory=lambda: os.environ.get("CKG_NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.environ.get("CKG_NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.environ.get("CKG_NEO4J_PASSWORD", "ckg-dev-password"))
    neo4j_database: str | None = field(default_factory=lambda: os.environ.get("CKG_NEO4J_DATABASE") or None)
    host: str = field(default_factory=lambda: os.environ.get("CKG_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("CKG_PORT", "8765")))
    # Raw layer: full scrubbed transcripts. Never served to other developers.
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("CKG_DATA_DIR", "data")).resolve())
    # Empty means open dev mode (no auth). Set this before sharing the server.
    api_tokens: dict[str, str] = field(default_factory=lambda: _tokens(os.environ.get("CKG_API_TOKENS", "")))
    # Who requests without a token or name are credited to (MCP calls and viewer edits
    # on a server running on the developer's own machine): the git author name.
    default_user: str = field(default_factory=_git_user)
    distill_enabled: bool = field(default_factory=lambda: os.environ.get("CKG_DISTILL", "1") == "1")
    distill_model: str = field(default_factory=lambda: os.environ.get("CKG_DISTILL_MODEL", "claude-opus-5-5"))
    distill_effort: str = field(default_factory=lambda: os.environ.get("CKG_DISTILL_EFFORT", "medium"))
    # A session is distilled once it has been quiet this long (or right away when it ends).
    settle_minutes: float = field(default_factory=lambda: float(os.environ.get("CKG_SETTLE_MINUTES", "10")))
    worker_interval_s: float = field(default_factory=lambda: float(os.environ.get("CKG_WORKER_INTERVAL", "30")))
    run_worker: bool = field(default_factory=lambda: os.environ.get("CKG_RUN_WORKER", "1") == "1")
    max_transcript_chars: int = field(default_factory=lambda: int(os.environ.get("CKG_MAX_TRANSCRIPT_CHARS", "600000")))
    # Semantic search: a small local embedding model (no API key). The running server
    # always loads it; hooks and CLI commands never do.
    embed_model: str = field(default_factory=lambda: os.environ.get("CKG_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    embed_dim: int = field(default_factory=lambda: int(os.environ.get("CKG_EMBED_DIM", "384")))
    model_dir: Path = field(default_factory=lambda: Path(os.environ.get("CKG_MODEL_DIR", "data/models")).resolve())

    @property
    def open_mode(self) -> bool:
        return not self.api_tokens
