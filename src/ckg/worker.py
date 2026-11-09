"""Background job: distill sessions that have gone quiet or ended.

The queue is the graph itself (Session.distill_status), so pending work
survives restarts without a separate queue service.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

import anthropic

from . import distill, graph
from .config import Settings
from .db import DB
from .transcript import parse_transcript, render

log = logging.getLogger(__name__)


def make_client(settings: Settings) -> anthropic.AsyncAnthropic | None:
    if not settings.distill_enabled:
        return None
    # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    return anthropic.AsyncAnthropic()


async def distill_session(db: DB, settings: Settings, client: anthropic.AsyncAnthropic | None, s: dict) -> dict:
    sid = s["id"]
    raw = Path(s.get("raw_path") or "")
    if not raw.is_file():
        await graph.set_distill_state(db, sid, "error", error="raw transcript missing", attempts=99)
        return {"status": "error"}
    parsed = parse_transcript(raw.read_text(encoding="utf-8").splitlines())
    msgs = parsed.messages
    start = min(int(s.get("distilled_upto") or 0), len(msgs))
    if s.get("captured_at"):
        # Claude already saved this session's knowledge itself up to that moment (capture.py).
        start = max(start, _first_after(msgs, s["captured_at"]))
    # Knowledge comes from what the user said and what was changed. A tail of only
    # Claude's replies (such as its closing summary) isn't worth a model call.
    if not any(m.role in ("user", "edit") for m in msgs[start:]):
        done = "captured" if s.get("captured_at") else "distilled"
        await graph.set_distill_state(db, sid, done, distilled_upto=len(msgs), error="")
        return {"status": "nothing new"}
    if client is None:
        await graph.set_distill_state(db, sid, "raw_only", error="distilling is turned off")
        return {"status": "raw_only"}

    transcript, truncated = render(
        msgs, start=start, repo_root=s.get("repo_root"), max_chars=settings.max_transcript_chars
    )
    if truncated:
        log.warning("Session %s transcript cut to %d chars for distilling", sid, settings.max_transcript_chars)
    prior_intent, prior = await distill.gather_prior(db, s)
    prompt = distill.build_prompt(
        repo=s["repo"], branch=s.get("branch"), transcript=transcript, first_ref=start, truncated=truncated,
        prior_intent=prior_intent, prior_decisions=list(prior.values()),
    )
    out = await distill.call_claude(client, settings, prompt)
    created = await distill.apply(
        db, out, session=s, refmap={f"m{i}": msgs[i].uuid for i in range(start, len(msgs))},
        prior_intent=prior_intent, prior_decision_ids=set(prior),
    )
    await graph.set_distill_state(db, sid, "distilled", distilled_upto=len(msgs), truncated=truncated, error="")
    log.info("Distilled session %s: %s", sid, {k: len(v) for k, v in created.items()})
    return {"status": "distilled", **created}


def _first_after(msgs: list, iso: str) -> int:
    """Index of the first message after the given time; messages without a time count as before."""
    cut = datetime.fromisoformat(iso)
    for i, m in enumerate(msgs):
        try:
            if m.ts and datetime.fromisoformat(m.ts) > cut:
                return i
        except ValueError:
            continue
    return len(msgs)


async def process(db: DB, settings: Settings, client, s: dict) -> dict:
    try:
        return await distill_session(db, settings, client, s)
    except distill.DistillError as e:
        log.warning("Distilling session %s failed: %s", s["id"], e)
        if e.no_credentials:  # not the session's fault; `ckg distill` picks it up later
            await graph.set_distill_state(db, s["id"], "raw_only", error=str(e))
            return {"status": "raw_only", "error": str(e)}
        await graph.set_distill_state(
            db, s["id"], "error", error=str(e), attempts=(s.get("attempts") or 0) + (1 if e.retry else 99)
        )
        return {"status": "error", "error": str(e)}
    except Exception as e:  # keep the worker alive; the session is retried later
        log.exception("Distilling session %s crashed", s["id"])
        await graph.set_distill_state(db, s["id"], "error", error=repr(e), attempts=(s.get("attempts") or 0) + 1)
        return {"status": "error", "error": repr(e)}


async def run_once(db: DB, settings: Settings, client=None, *, include_waiting: bool = False) -> list[dict]:
    """Distill ready sessions. include_waiting also retries sessions that were kept
    raw because distilling was off or credentials were missing."""
    client = client if client is not None else make_client(settings)
    if include_waiting and client is not None:
        await graph.requeue_raw_only(db)
    results = []
    for s in await graph.pending_sessions(db, settle_minutes=settings.settle_minutes):
        results.append({"session": s["id"], **await process(db, settings, client, s)})
    return results


async def run_forever(db: DB, settings: Settings, stop: asyncio.Event) -> None:
    client = make_client(settings)
    while not stop.is_set():
        try:
            await run_once(db, settings, client)
        except Exception:
            log.exception("Worker pass failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=settings.worker_interval_s)
        except TimeoutError:
            pass
