import json

import pytest
from fakes import FakeClient

from ckg import distill, graph as g, worker
from ckg.distill import (
    CodeOut, DecisionOut, DistillOut, DroppedFact, FactOut, IntentOut, PriorReview, RejectedOut,
)
from ckg.ingest import ingest_transcript
from ckg.model import TranscriptMeta

REPO = "github.com/acme/pay"


def _transcript(session_id, prompts):
    lines = []
    for i, (user, edit) in enumerate(prompts):
        lines.append(json.dumps({"type": "user", "uuid": f"{session_id}-u{i}", "sessionId": session_id,
                                 "gitBranch": "feature/retry", "message": {"content": user}}))
        lines.append(json.dumps({"type": "assistant", "uuid": f"{session_id}-a{i}", "sessionId": session_id,
                                 "message": {"content": [{"type": "text", "text": "ok"}, {
                                     "type": "tool_use", "id": f"t{i}", "name": "Edit",
                                     "input": {"file_path": f"/repo/{edit}", "old_string": "a", "new_string": "b"}}]}}))
    return "\n".join(lines)


FIRST = DistillOut(
    has_knowledge=True,
    intent=IntentOut(
        continues_prior=False, title="Add payment retry", statement="Retry failed card payments",
        change_reason=None, evidence=["m0"], dropped_prior_facts=[],
        new_facts=[
            FactOut(key="f1", statement="Must stay under 5s", kind="constraint", evidence=["m0"]),
            FactOut(key="f2", statement="Don't use a queue: provider rate-limits us", kind="correction", evidence=["m3"]),
        ],
    ),
    decisions=[DecisionOut(
        title="Retry 3x with backoff", chosen="3 retries with exponential backoff", why="provider rate-limits us",
        why_status="stated", because_of=["f1", "f2"],
        rejected=[RejectedOut(option="queue + worker", why="user said no", evidence=["m3"])],
        code=[CodeOut(path="src/retry.py", symbol="retry_payment")], depends_on=[], supersedes=[], evidence=["m1"],
    )],
    prior_reviews=[],
)


async def _ingest(db, settings, sid, prompts):
    meta = TranscriptMeta(repo=REPO, repo_root="/repo", branch="feature/retry", author="dev-a", ended=True)
    await ingest_transcript(db, settings, sid, _transcript(sid, prompts), meta)
    return await g.pending_sessions(db, settle_minutes=10)


async def test_first_session_becomes_intent_facts_and_decision(db, settings):
    [s] = await _ingest(db, settings, "s1", [("Add retry", "src/retry.py"), ("No queue please", "src/retry.py")])
    client = FakeClient(FIRST)
    result = await worker.distill_session(db, settings, client, s)
    assert result["status"] == "distilled"
    assert "PRIOR INTENT: none" in client.prompts[0] and "[m2] EDIT: src/retry.py" in client.prompts[0]
    assert client.calls[0]["fallbacks"] == "default"

    [d] = (await g.get_context(db, path="src/retry.py"))["decisions"]
    assert d["title"] == "Retry 3x with backoff" and d["status"] == "draft"
    assert {r["title"] for r in d["reasons"]} == {"Must stay under 5s", "Don't use a queue: provider rate-limits us"}
    node = await g.get_node(db, d["id"])
    assert node["evidence"] == ["s1-a0"]  # m1 is the first edit, from assistant message s1-a0
    session = await g.get_node(db, "s1")
    assert session["distill_status"] == "distilled" and session["distilled_upto"] == 6


async def test_second_session_drops_a_fact_supersedes_and_flags(db, settings):
    [s1] = await _ingest(db, settings, "s1", [("Add retry", "src/retry.py")])
    await worker.distill_session(db, settings, FakeClient(FIRST), s1)
    intent_id = (await g.prior_intent(db, session_id="s2", repo=REPO, branch="feature/retry"))["id"]
    facts = {f["title"]: f["id"] for f in (await g.intent_with_facts(db, intent_id))["facts"]}
    [old] = (await g.get_context(db, path="src/retry.py"))["decisions"]

    second = DistillOut(
        has_knowledge=True,
        intent=IntentOut(
            continues_prior=True, title="Add payment retry without latency cap", statement="Retry; latency cap removed",
            change_reason="product removed the 5s limit", evidence=["m0"],
            new_facts=[FactOut(key="f9", statement="Max 30s total", kind="constraint", evidence=["m0"])],
            dropped_prior_facts=[DroppedFact(fact_id=facts["Must stay under 5s"], reason="product removed the 5s limit",
                                             replaced_by="f9", evidence=["m0"])],
        ),
        decisions=[],
        prior_reviews=[PriorReview(decision_id=old["id"], verdict="contradicted", reason="backoff raised to 10 tries",
                                   evidence=["m1"])],
    )
    [s2] = await _ingest(db, settings, "s2", [("Latency cap is gone", "src/retry.py")])
    client = FakeClient(second)
    await worker.distill_session(db, settings, client, s2)

    assert f"PRIOR INTENT ({intent_id})" in client.prompts[0]
    assert old["id"] in client.prompts[0]
    intent = await g.intent_with_facts(db, intent_id)
    assert intent["version"] == 2 and intent["version_reason"] == "product removed the 5s limit"
    assert {f["title"] for f in intent["facts"]} == {"Don't use a queue: provider rate-limits us", "Max 30s total"}
    [alert] = await g.dropped_fact_alerts(db)
    assert alert["decision_id"] == old["id"] and alert["fact"] == "Must stay under 5s"
    flagged = await g.get_node(db, old["id"])
    assert flagged["flagged_count"] == 1 and flagged["last_flag_by"] == "dev-a"  # the session's author
    note = next(link for link in (await g.history(db, old["id"]))["links"] if link["type"] == "ABOUT")
    assert (await g.get_node(db, note["other_id"]))["source"] == "agent"  # Claude wrote the flag note


async def test_dropping_a_fact_alone_makes_a_new_goal_version(db, settings):
    [s1] = await _ingest(db, settings, "s1", [("Add retry", "src/retry.py")])
    await worker.distill_session(db, settings, FakeClient(FIRST), s1)
    prior = await g.prior_intent(db, session_id="s2", repo=REPO, branch="feature/retry")
    latency = next(f["id"] for f in prior["facts"] if f["title"] == "Must stay under 5s")

    # The goal text doesn't change (no change_reason); only a fact is dropped.
    only_drop = DistillOut(
        has_knowledge=True,
        intent=IntentOut(
            continues_prior=True, title=prior["title"], statement=prior["body"], change_reason=None, evidence=[],
            new_facts=[], dropped_prior_facts=[DroppedFact(fact_id=latency, reason="the 5s limit was removed",
                                                           replaced_by=None, evidence=[])],
        ),
        decisions=[], prior_reviews=[],
    )
    [s2] = await _ingest(db, settings, "s2", [("Limit is gone", "src/retry.py")])
    await worker.distill_session(db, settings, FakeClient(only_drop), s2)

    h = await g.history(db, prior["id"])
    assert h["node"]["version"] == 2
    assert h["node"]["title"] == prior["title"]  # text kept, only the facts moved on
    assert h["node"]["version_reason"] == 'Facts changed. dropped "Must stay under 5s": the 5s limit was removed'
    [ended] = [link for link in h["links"] if link["type"] == "HAS_FACT" and link["props"].get("valid_to")]
    assert ended["props"]["until_v"] == 2
    [alert] = await g.dropped_fact_alerts(db)
    assert alert["dropped_in_version"] == 2


async def test_unknown_ids_from_the_model_are_ignored(db, settings):
    [s] = await _ingest(db, settings, "s1", [("Add retry", "src/retry.py")])
    out = FIRST.model_copy(deep=True)
    out.decisions[0].supersedes = ["dec_madeup"]
    out.decisions[0].depends_on = ["dec_madeup2"]
    out.prior_reviews = [PriorReview(decision_id="dec_madeup", verdict="contradicted", reason=None, evidence=[])]
    await worker.distill_session(db, settings, FakeClient(out), s)
    [d] = (await g.get_context(db, path="src/retry.py"))["decisions"]
    assert d["replaced"] == [] and d["depends_on"] == []


async def test_nothing_worth_keeping(db, settings):
    [s] = await _ingest(db, settings, "s1", [("fix typo", "README.md")])
    empty = DistillOut(has_knowledge=False, intent=None, decisions=[], prior_reviews=[])
    await worker.distill_session(db, settings, FakeClient(empty), s)
    assert await db.run("MATCH (n:Decision) RETURN n") == []
    assert (await g.get_node(db, "s1"))["distill_status"] == "distilled"


async def test_refusal_marks_session_without_endless_retries(db, settings):
    [s] = await _ingest(db, settings, "s1", [("Add retry", "src/retry.py")])
    result = await worker.process(db, settings, FakeClient(stop_reason="refusal"), s)
    assert result["status"] == "error" and "declined" in result["error"]
    node = await g.get_node(db, "s1")
    assert node["distill_status"] == "error" and node["attempts"] >= 3
    assert await g.pending_sessions(db, settle_minutes=0) == []


async def test_missing_credentials_waits_then_distills_later(db, settings):
    [s] = await _ingest(db, settings, "s1", [("Add retry", "src/retry.py")])

    class NoCreds(FakeClient):
        async def _parse(self, **kwargs):
            raise TypeError("Could not resolve authentication method. Expected one of api_key, auth_token")

    result = await worker.process(db, settings, NoCreds(), s)
    assert result["status"] == "raw_only" and "ANTHROPIC_API_KEY" in result["error"]
    assert await g.pending_sessions(db, settle_minutes=0) == []

    [done] = await worker.run_once(db, settings, FakeClient(FIRST), include_waiting=True)
    assert done["session"] == "s1" and done["status"] == "distilled"


async def test_reupload_does_not_double_count_edits(db, settings):
    await _ingest(db, settings, "s1", [("a", "src/retry.py"), ("b", "src/retry.py")])
    await _ingest(db, settings, "s1", [("a", "src/retry.py"), ("b", "src/retry.py")])
    [row] = await db.run("MATCH (c:Change) RETURN c.edits AS edits")
    assert row["edits"] == 2


async def test_ingest_scrubs_secrets_before_storing(db, settings):
    await _ingest(db, settings, "s1", [("my key is sk-ant-api03-abcdefghijklmnopqrstuvwxyz012345", "src/a.py")])
    raw = (settings.data_dir / "transcripts" / "s1.jsonl").read_text()
    assert "sk-ant-api03" not in raw and "[REDACTED:anthropic_key]" in raw


async def test_bad_session_id_is_rejected(db, settings):
    meta = TranscriptMeta(repo=REPO, repo_root="/repo")
    with pytest.raises(g.GraphError):
        await ingest_transcript(db, settings, "../../etc/passwd", "", meta)


def test_prompt_lists_prior_knowledge():
    prompt = distill.build_prompt(
        repo=REPO, branch="feature/retry", transcript="[m4] USER: hi", first_ref=4, truncated=True,
        prior_intent={"id": "int_1", "title": "Add retry", "body": "Retry payments", "facts": [{"id": "fact_1", "title": "Under 5s"}]},
        prior_decisions=[{"id": "dec_1", "title": "Retry 3x", "chosen": "3x", "why": None}],
    )
    assert "PRIOR INTENT (int_1): Add retry" in prompt
    assert "- fact_1: Under 5s" in prompt
    assert "- dec_1: Retry 3x. Chosen: 3x. Why: unknown" in prompt
    assert "Older lines were cut" in prompt and "before m4 were already processed" in prompt
