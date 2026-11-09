import json

import pytest
from fakes import FakeClient

from ckg import capture, graph as g, worker
from ckg.capture import SessionDecision, SessionDroppedFact, SessionFact, SessionIntent, SessionReview
from ckg.distill import CodeOut, DistillOut
from ckg.ingest import ingest_transcript
from ckg.model import TranscriptMeta

REPO = "github.com/acme/pay"


async def _edit(db, sid="s1", path="src/retry.py"):
    await g.record_change(db, session_id=sid, repo=REPO, branch="feature/retry", path=path, tool="Edit", author="dev-a")


RETRY_GOAL = SessionIntent(
    continues_prior=False, title="Add payment retry", statement="Retry failed card payments",
    new_facts=[SessionFact(key="f1", statement="Must stay under 5s", kind="constraint"),
               SessionFact(key="f2", statement="No queue: provider rate-limits us", kind="correction")],
)
RETRY_DECISION = SessionDecision(
    title="Retry 3x with backoff", chosen="3 retries, exponential backoff", why="provider rate-limits us",
    because_of=["f1", "f2"], code=[CodeOut(path="src/retry.py", symbol="retry_payment")],
)


async def test_asks_once_per_batch_of_edits(db):
    assert await capture.capture_check(db, "s1") == {"needed": False}  # unknown session
    await _edit(db)
    check = await capture.capture_check(db, "s1")
    assert check["needed"]
    text = check["instructions"]
    assert 'session_id "s1"' in text and "save_session_knowledge" in text
    assert "Files this session changed since the last save: src/retry.py" in text
    assert "Never invent a reason" in text and "PRIOR INTENT: none" in text

    created = await capture.save(db, "s1", has_knowledge=True, intent=RETRY_GOAL, decisions=[RETRY_DECISION], reviews=[])
    assert len(created["intents"]) == 1 and len(created["facts"]) == 2 and len(created["decisions"]) == 1
    assert await capture.capture_check(db, "s1") == {"needed": False}  # saved, nothing new

    await _edit(db, path="src/fees.py")  # a new edit right after the save
    check = await capture.capture_check(db, "s1")
    assert check["needed"] and "since the last save: src/fees.py" in check["instructions"]
    # The second ask shows what the first save wrote, so Claude continues it instead of duplicating.
    assert "PRIOR INTENT (int_" in check["instructions"] and "Retry 3x with backoff" in check["instructions"]


async def test_saved_knowledge_is_drafts_linked_to_code(db):
    await _edit(db)
    await capture.save(db, "s1", has_knowledge=True, intent=RETRY_GOAL, decisions=[RETRY_DECISION], reviews=[])
    [d] = (await g.get_context(db, path="src/retry.py"))["decisions"]
    assert d["status"] == "draft" and d["why_status"] == "stated"
    assert d["code"] == ["src/retry.py#retry_payment"]
    assert {r["title"] for r in d["reasons"]} == {"Must stay under 5s", "No queue: provider rate-limits us"}
    node = await g.get_node(db, d["id"])
    assert node["created_by"] == "dev-a" and node["evidence"] == []
    session = await g.get_node(db, "s1")
    assert session["distill_status"] == "captured" and session["captured_at"]


async def test_second_session_drops_fact_and_reviews_prior_decision(db):
    await _edit(db, "s1")
    await capture.save(db, "s1", has_knowledge=True, intent=RETRY_GOAL, decisions=[RETRY_DECISION], reviews=[])
    await _edit(db, "s2")
    prior = await g.prior_intent(db, session_id="s2", repo=REPO, branch="feature/retry")
    latency = next(f["id"] for f in prior["facts"] if f["title"] == "Must stay under 5s")
    [old] = (await g.get_context(db, path="src/retry.py"))["decisions"]

    await capture.save(
        db, "s2", has_knowledge=True,
        intent=SessionIntent(continues_prior=True, title=prior["title"], statement=prior["body"],
                             dropped_prior_facts=[SessionDroppedFact(fact_id=latency, reason="limit removed")]),
        decisions=[],
        reviews=[SessionReview(decision_id=old["id"], verdict="still_valid")],
    )
    intent = await g.intent_with_facts(db, prior["id"])
    assert intent["version"] == 2 and "limit removed" in intent["version_reason"]
    assert (await g.get_node(db, old["id"]))["last_confirmed_session"] == "s2"
    [alert] = await g.dropped_fact_alerts(db)
    assert alert["decision_id"] == old["id"] and alert["dropped_in_version"] == 2


async def test_nothing_to_keep_still_counts_as_saved(db):
    await _edit(db)
    created = await capture.save(db, "s1", has_knowledge=False, intent=None, decisions=[], reviews=[])
    assert not any(created.values())
    assert await capture.capture_check(db, "s1") == {"needed": False}


async def test_unknown_session_is_rejected(db):
    with pytest.raises(g.GraphError, match="Unknown session"):
        await capture.save(db, "nope", has_knowledge=False, intent=None, decisions=[], reviews=[])


def _line(kind, uuid, ts, content):
    return json.dumps({"type": kind, "uuid": uuid, "sessionId": "s1", "timestamp": ts, "message": {"content": content}})


async def test_background_distiller_skips_what_claude_already_saved(db, settings):
    await _edit(db)
    await capture.save(db, "s1", has_knowledge=True, intent=RETRY_GOAL, decisions=[RETRY_DECISION], reviews=[])
    captured_at = (await g.get_node(db, "s1"))["captured_at"]
    before = "2020-01-01T00:00:00.000Z"
    meta = TranscriptMeta(repo=REPO, repo_root="/repo", branch="feature/retry", author="dev-a", ended=True)
    lines = [_line("user", "u1", before, "Add retry"),
             _line("assistant", "a1", before, [{"type": "text", "text": "Done."}])]
    await ingest_transcript(db, settings, "s1", "\n".join(lines), meta)
    [s] = await g.pending_sessions(db, settle_minutes=0)

    client = FakeClient()  # would fail if called
    result = await worker.distill_session(db, settings, client, s)
    assert result == {"status": "nothing new"} and client.calls == []
    assert (await g.get_node(db, "s1"))["distill_status"] == "captured"

    # Only work after the save (here, a later user correction) goes to the model.
    after = "2999-01-01T00:00:00.000Z"
    lines.append(_line("user", "u2", after, "Actually, cap retries at 2"))
    await ingest_transcript(db, settings, "s1", "\n".join(lines), meta)
    [s] = await g.pending_sessions(db, settle_minutes=0)
    assert s["captured_at"] == captured_at
    empty = DistillOut(has_knowledge=False, intent=None, decisions=[], prior_reviews=[])
    client = FakeClient(empty)
    await worker.distill_session(db, settings, client, s)
    prompt = client.prompts[0]
    assert "[m2] USER: Actually, cap retries at 2" in prompt and "Add retry" not in prompt.split("TRANSCRIPT:")[1]


async def test_reupload_does_not_trigger_a_new_ask(db, settings):
    await _edit(db)
    await capture.save(db, "s1", has_knowledge=False, intent=None, decisions=[], reviews=[])
    edit = json.dumps({"type": "assistant", "uuid": "a1", "sessionId": "s1", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": "/repo/src/retry.py"}}]}})
    meta = TranscriptMeta(repo=REPO, repo_root="/repo", branch="feature/retry", author="dev-a")
    await ingest_transcript(db, settings, "s1", edit, meta)  # same single edit the hook already counted
    assert await capture.capture_check(db, "s1") == {"needed": False}
