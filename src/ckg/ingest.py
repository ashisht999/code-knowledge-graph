from __future__ import annotations

import re
from collections import Counter

from . import graph
from .common import scrub_jsonl
from .config import Settings
from .db import DB
from .model import TranscriptMeta
from .transcript import parse_transcript, repo_relative

_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")


async def ingest_transcript(db: DB, settings: Settings, session_id: str, text: str, meta: TranscriptMeta) -> dict:
    """Store the raw transcript (private layer) and queue the session for distilling."""
    if not _SESSION_ID.fullmatch(session_id):
        raise graph.GraphError("Bad session id")
    # The hook already scrubs on the developer's machine; this is the second line of defense.
    text = scrub_jsonl(text)
    raw_dir = settings.data_dir / "transcripts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{session_id}.jsonl"
    raw_path.write_text(text, encoding="utf-8")

    parsed = parse_transcript(text.splitlines())
    counts = Counter(
        rel for m in parsed.edits if (rel := repo_relative(m.path, meta.repo_root))
    )
    await graph.upsert_session(
        db, session_id, repo=meta.repo, branch=meta.branch or parsed.branch, author=meta.author,
        title=parsed.title, raw_path=str(raw_path), repo_root=meta.repo_root, ended=meta.ended,
        transcript_uploaded=True,
    )
    await graph.sync_changes(
        db, session_id=session_id, repo=meta.repo, branch=meta.branch or parsed.branch,
        author=meta.author, counts=dict(counts),
    )
    return {"session_id": session_id, "messages": len(parsed.messages), "files": len(counts)}
