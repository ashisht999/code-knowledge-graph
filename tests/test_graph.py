import pytest

from ckg import graph as g
from ckg.model import CodeRef, RejectedIn

REPO = "github.com/acme/pay"


async def _retry_story(db):
    """Session 1 adds retry: an intent with two facts and a decision resting on both."""
    await g.record_change(db, session_id="s1", repo=REPO, branch="feature/retry", path="src/retry.py",
                          tool="Edit", author="dev-a")
    iid = await g.create_intent(db, "Add retry", "Retry failed payments", by="dev-a", source="agent", session_id="s1")
    latency = await g.add_fact(db, iid, "Must stay under 5s", fact_kind="constraint", by="dev-a", source="agent", since_v=1)
    retry = await g.add_fact(db, iid, "Retry on failure", fact_kind="requirement", by="dev-a", source="agent", since_v=1)
    did = await g.create_decision(
        db, title="Retry 3x with backoff", chosen="3 retries, exponential backoff", why="provider rate-limits us",
        by="dev-a", source="agent", rejected=[RejectedIn(option="queue + worker", why="too slow to ship")],
        code=[CodeRef(path="src/retry.py", symbol="retry_payment", repo=REPO)], because_of=[latency, retry],
        session_id="s1",
    )
    return iid, latency, retry, did


async def test_agent_writes_are_drafts_and_context_finds_them(db):
    iid, latency, retry, did = await _retry_story(db)
    ctx = await g.get_context(db, path="src/retry.py")
    [d] = ctx["decisions"]
    assert d["id"] == did and d["status"] == "draft"
    assert d["code"] == ["src/retry.py#retry_payment"]
    assert {r["id"] for r in d["reasons"]} == {latency, retry}
    assert d["rejected"] == [{"title": "queue + worker", "body": "too slow to ship"}]
    assert [i["id"] for i in ctx["intents"]] == [iid]
    assert (await g.get_node(db, did))["fetched_count"] == 1


async def test_editing_keeps_old_versions_with_reasons(db):
    iid, *_ = await _retry_story(db)
    v = await g.update_node(db, iid, {"title": "Retry with backoff"}, reason="provider rate limits", by="dev-b")
    assert v == 2
    h = await g.history(db, iid)
    assert [(x["v"], x["title"]) for x in h["versions"]] == [(1, "Add retry")]
    assert h["node"]["title"] == "Retry with backoff"
    assert h["node"]["version_reason"] == "provider rate limits"


async def test_dropping_a_fact_raises_an_alert_on_decisions_that_rest_on_it(db):
    iid, latency, _, did = await _retry_story(db)
    assert await g.dropped_fact_alerts(db) == []
    v = await g.update_node(db, iid, {"title": "Retry, no latency limit"}, reason="product dropped the limit", by="pm")
    await g.drop_fact(db, iid, latency, reason="product dropped the limit", by="pm", until_v=v)
    [alert] = await g.dropped_fact_alerts(db)
    assert (alert["decision_id"], alert["fact_id"], alert["dropped_in_version"]) == (did, latency, 2)
    # The dropped link is still there as history.
    links = (await g.history(db, iid))["links"]
    ended = [link for link in links if link["props"].get("valid_to")]
    assert [link["other_id"] for link in ended] == [latency]
    # Reviewing it clears the alert.
    await g.resolve_alert(db, did, latency, reason="backoff caps total time anyway", by="lead")
    assert await g.dropped_fact_alerts(db) == []


async def test_first_edit_in_a_new_session_shows_existing_decisions(db):
    _, _, _, did = await _retry_story(db)
    first = await g.record_change(db, session_id="s2", repo=REPO, branch="main", path="src/retry.py",
                                  tool="Edit", author="dev-b")
    assert first["first_touch"] and [d["id"] for d in first["decisions"]] == [did]
    again = await g.record_change(db, session_id="s2", repo=REPO, branch="main", path="src/retry.py",
                                  tool="Edit", author="dev-b")
    assert not again["first_touch"] and again["decisions"] == []


async def test_link_types_and_kinds_are_validated(db):
    _, latency, _, did = await _retry_story(db)
    with pytest.raises(g.GraphError, match="Unknown link type"):
        await g.link(db, did, latency, "RELATES_TOO", reason="x", by="a", user=True)
    with pytest.raises(g.GraphError, match="can't go from Fact to Decision"):
        await g.link(db, latency, did, "DEPENDS_ON", reason="x", by="a", user=True)
    with pytest.raises(g.GraphError, match="created by the system"):
        await g.link(db, did, latency, "HAS_FACT", reason="x", by="a", user=True)
    assert await g.link(db, did, latency, "RELATED_TO", reason="x", by="a", user=True)
    assert not await g.link(db, did, latency, "RELATED_TO", reason="again", by="a", user=True)
    proposed = await db.one("MATCH (p:ProposedLinkType {name: 'RELATES_TOO'}) RETURN p.count AS n")
    assert proposed["n"] == 1


async def test_supersede_keeps_the_old_decision(db):
    _, _, _, old = await _retry_story(db)
    new = await g.create_decision(db, title="Use a queue", chosen="queue + worker", why="volume grew",
                                  by="dev-c", source="human", code=[CodeRef(path="src/retry.py", repo=REPO)],
                                  supersedes=[(old, "volume grew past 10k/day")])
    old_node = await g.get_node(db, old)
    assert old_node["status"] == "superseded" and old_node["superseded_by"] == new
    [d] = (await g.get_context(db, path="src/retry.py"))["decisions"]
    assert d["id"] == new and d["replaced"][0]["id"] == old


async def test_feedback_counts_and_flags(db):
    _, _, _, did = await _retry_story(db)
    await g.feedback(db, did, "used", by="dev-b")
    await g.feedback(db, did, "outdated", by="dev-b", note="we moved to a queue")
    n = await g.get_node(db, did)
    assert (n["used_count"], n["flagged_count"], n["last_flag"]) == (1, 1, "outdated")
    notes = [link for link in (await g.history(db, did))["links"] if link["type"] == "ABOUT"]
    assert notes and notes[0]["other_title"].startswith("Flagged outdated")


# months=-1 puts the cutoff in the future, so every node counts as not used recently.


async def test_archive_keeps_knowledge_reachable_from_live_code(db):
    await _retry_story(db)
    orphan = await g.create_decision(db, title="Old idea", chosen="x", why=None, by="a", source="human")
    found = await g.archive(db, months=-1, dry_run=True)
    assert [f["id"] for f in found] == [orphan]
    await db.run("MATCH (n:Node {id: $id}) SET n.pinned = true", {"id": orphan})
    assert await g.archive(db, months=-1, dry_run=True) == []
    assert await g.archive(db, months=6, dry_run=True) == []  # recent nodes are always kept


async def test_archive_applies_and_hides_from_search(db):
    orphan = await g.create_decision(db, title="Forgotten caching idea", chosen="x", why=None, by="a", source="human")
    assert [r["id"] for r in await g.search(db, "caching")] == [orphan]
    await g.archive(db, months=-1, dry_run=False)
    assert await g.search(db, "caching") == []
    assert [r["id"] for r in await g.search(db, "caching", include_archived=True)] == [orphan]


async def test_search_shows_which_decision_rejected_an_option(db):
    _, _, _, did = await _retry_story(db)
    [hit] = [r for r in await g.search(db, "worker") if r["kind"] == "Option"]
    assert hit["rejected_by"] == did and hit["rejected_by_title"] == "Retry 3x with backoff"


async def test_resolve_code_matches_absolute_paths_to_known_files(db):
    await _retry_story(db)
    cid = await g.resolve_code(db, CodeRef(path="/Users/me/work/pay/src/retry.py"))
    assert cid == f"code:{REPO}:src/retry.py"


async def test_prior_intent_follows_the_branch_but_not_main(db):
    iid, *_ = await _retry_story(db)
    assert (await g.prior_intent(db, session_id="s9", repo=REPO, branch="feature/retry"))["id"] == iid
    assert await g.prior_intent(db, session_id="s9", repo=REPO, branch="main") is None


async def test_neighborhood_and_overview_shapes(db):
    _, _, _, did = await _retry_story(db)
    nb = await g.neighborhood(db, did, depth=1)
    kinds = {n["kind"] for n in nb["nodes"]}
    assert {"Decision", "Fact", "Option", "Code", "Session"} <= kinds
    assert all({"source", "target", "type", "ended"} <= set(e) for e in nb["edges"])
    ov = await g.overview(db)
    assert any(n["id"] == did for n in ov["nodes"])
