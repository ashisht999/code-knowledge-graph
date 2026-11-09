"""REST API: used by the Claude Code hooks and the graph viewer UI."""

from __future__ import annotations

import dataclasses
import gzip
import json
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ValidationError

from . import capture, graph, render, semantic, worker
from .db import DB
from .ingest import ingest_transcript
from .model import ChangeEvent, DecisionIn, FeedbackIn, LinkIn, NodePatch, NoteIn, TranscriptMeta

router = APIRouter(prefix="/api")


def _db(request: Request) -> DB:
    return request.app.state.db


def _user(request: Request) -> str:
    return getattr(request.state, "user", None) or request.app.state.settings.default_user


@router.get("/health")
async def health() -> dict:
    return {"ok": True}


# ---------------------------------------------------------------- hooks


@router.post("/events/change")
async def change_event(ev: ChangeEvent, request: Request) -> dict:
    author = _user(request) if request.app.state.settings.api_tokens else (ev.author or _user(request))
    result = await graph.record_change(
        _db(request), session_id=ev.session_id, repo=ev.repo, branch=ev.branch, path=ev.path, tool=ev.tool, author=author
    )
    return {"first_touch": result["first_touch"], "context": render.edit_context_text(result, ev.path)}


@router.post("/sessions/{session_id}/transcript")
async def upload_transcript(session_id: str, request: Request) -> dict:
    """Body: {"meta": {...TranscriptMeta}, "transcript": "<jsonl>"}, optionally gzip-encoded."""
    raw = await request.body()
    if request.headers.get("content-encoding") == "gzip":
        raw = gzip.decompress(raw)
    try:
        body = json.loads(raw)
        meta = TranscriptMeta(**body["meta"])
        text = body["transcript"]
    except (ValueError, KeyError, TypeError, ValidationError) as e:
        raise HTTPException(400, f"Bad upload: {e}") from e
    if request.app.state.settings.api_tokens:
        meta.author = _user(request)
    return await ingest_transcript(_db(request), request.app.state.settings, session_id, text, meta)


@router.post("/sessions/{session_id}/capture-check")
async def capture_check(session_id: str, request: Request) -> dict:
    """Asked by the Stop hook: does Claude need to save this session's knowledge before finishing?"""
    return await capture.capture_check(_db(request), session_id)


@router.get("/context/session-start")
async def session_start(repo: str, request: Request, branch: str | None = None, files: str = "") -> dict:
    ctx = await graph.session_start_context(
        _db(request), repo=repo, branch=branch, files=[f for f in files.split(",") if f]
    )
    return {"context": render.session_start_text(ctx, branch=branch)}


# ---------------------------------------------------------------- reading


@router.get("/context")
async def context(
    request: Request, path: str | None = None, repo: str | None = None, symbol: str | None = None,
    query: str | None = None, limit: int = 8,
) -> dict:
    return await graph.get_context(_db(request), path=path, repo=repo, symbol=symbol, query=query, limit=limit)


@router.get("/search")
async def search(q: str, request: Request, limit: int = 20, archived: bool = False) -> list[dict]:
    if archived:  # archived nodes have no embeddings; words only
        return await graph.search(_db(request), q, limit=limit, include_archived=True)
    results, _ = await semantic.hybrid_search(_db(request), request.app.state.embedder, q, limit=limit)
    return results


@router.get("/ask")
async def ask(q: str, request: Request, also: Annotated[list[str], Query()] = []) -> dict:
    """q: the question. also: optional rephrasings in other words (repeat the parameter)."""
    result = await semantic.ask(_db(request), request.app.state.embedder, q, rephrasings=also)
    return {"text": render.ask_text(result), **result}


@router.get("/status")
async def status(request: Request) -> dict:
    embedder = request.app.state.embedder
    return {
        "semantic_search": "off" if embedder is None else "ready" if embedder.ready
        else ("failed: " + embedder.error) if embedder.error else "loading",
        "model": request.app.state.settings.embed_model if embedder else None,
    }


@router.get("/nodes/{node_id}")
async def node(node_id: str, request: Request) -> dict:
    h = await graph.history(_db(request), node_id)
    if not h:
        raise HTTPException(404, "No such node")
    return h


@router.get("/graph/neighborhood")
async def neighborhood(id: str, request: Request, depth: int = 2) -> dict:
    return await graph.neighborhood(_db(request), id, depth=depth)


@router.get("/graph/overview")
async def overview(request: Request, limit: int = 80) -> dict:
    return await graph.overview(_db(request), limit=limit)


@router.get("/alerts")
async def alerts(request: Request) -> list[dict]:
    return await graph.dropped_fact_alerts(_db(request))


@router.get("/sessions")
async def sessions(request: Request, limit: int = 30) -> list[dict]:
    return await graph.recent_sessions(_db(request), limit=limit)


# ---------------------------------------------------------------- editing


@router.patch("/nodes/{node_id}")
async def edit_node(node_id: str, patch: NodePatch, request: Request) -> dict:
    changes = patch.model_dump(exclude={"reason"}, exclude_none=True)
    version = await graph.update_node(_db(request), node_id, changes, reason=patch.reason, by=_user(request))
    return {"id": node_id, "version": version}


@router.post("/nodes/{node_id}/approve")
async def approve(node_id: str, request: Request) -> dict:
    return {"id": node_id, "version": await graph.approve(_db(request), node_id, by=_user(request))}


@router.post("/nodes/{node_id}/feedback")
async def feedback(node_id: str, body: FeedbackIn, request: Request) -> dict:
    return await graph.feedback(_db(request), node_id, body.kind, by=_user(request), note=body.note)


class PinIn(BaseModel):
    pinned: bool


@router.post("/nodes/{node_id}/pin")
async def pin(node_id: str, body: PinIn, request: Request) -> dict:
    await _db(request).run("MATCH (n:Node {id: $id}) SET n.pinned = $p", {"id": node_id, "p": body.pinned})
    return {"id": node_id, "pinned": body.pinned}


@router.post("/notes")
async def add_note(note: NoteIn, request: Request) -> dict:
    nid = await graph.add_note(
        _db(request), note.target_id, note.text, by=_user(request), media_url=note.media_url, at=note.at
    )
    return {"id": nid}


@router.post("/links")
async def add_link(body: LinkIn, request: Request) -> dict:
    made = await graph.link(
        _db(request), body.from_id, body.to_id, body.type, reason=body.reason, by=_user(request), user=True
    )
    return {"created": made}


@router.post("/links/end")
async def end_link(body: LinkIn, request: Request) -> dict:
    n = await graph.end_link(_db(request), body.from_id, body.to_id, body.type, reason=body.reason, by=_user(request))
    return {"ended": n}


@router.post("/decisions")
async def add_decision(d: DecisionIn, request: Request) -> dict:
    did = await graph.create_decision(
        _db(request), title=d.title, chosen=d.chosen, why=d.why, by=_user(request), source="human",
        rejected=d.rejected, code=d.code, because_of=d.because_of, depends_on=d.depends_on,
        supersedes=[(s, d.why or "replaced") for s in d.supersedes],
    )
    return {"id": did}


class ResolveIn(BaseModel):
    decision_id: str
    fact_id: str
    reason: str


@router.post("/alerts/resolve")
async def resolve_alert(body: ResolveIn, request: Request) -> dict:
    n = await graph.resolve_alert(_db(request), body.decision_id, body.fact_id, reason=body.reason, by=_user(request))
    return {"resolved": n}


# ---------------------------------------------------------------- admin


@router.post("/admin/archive")
async def archive(request: Request, months: float = 6, apply: bool = False) -> dict:
    found = await graph.archive(_db(request), months=months, dry_run=not apply, by=_user(request))
    return {"applied": apply, "count": len(found), "nodes": found}


@router.post("/admin/distill-now")
async def distill_now(request: Request) -> list[dict]:
    """Distill every waiting session now instead of waiting for it to go quiet."""
    settings = dataclasses.replace(request.app.state.settings, settle_minutes=0)
    return await worker.run_once(_db(request), settings, include_waiting=True)
