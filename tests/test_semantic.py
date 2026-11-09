import os

import pytest
from fakes import FakeEmbedder

from ckg import graph as g, render, semantic
from ckg.model import CodeRef, RejectedIn

REPO = "github.com/acme/pay"


async def _story(db):
    """A small graph with the shapes questions run into: rejected options, facts, a dropped fact."""
    iid = await g.create_intent(db, "Capture team knowledge", "Record why code changed", by="a", source="human")
    tickets = await g.add_fact(db, iid, "Do not depend on tickets; often there is none", fact_kind="correction",
                               by="a", source="human", since_v=1)
    limit = await g.add_fact(db, iid, "Keep latency under 5s", fact_kind="constraint", by="a", source="human", since_v=1)
    queue = await g.create_decision(
        db, title="The graph itself is the job list", chosen="Session status in Neo4j, polled by a worker",
        why="One fewer service to run", by="a", source="human",
        rejected=[RejectedIn(option="Redis plus a worker library", why="an extra service is not needed")],
        code=[CodeRef(path="src/worker.py", repo=REPO)], because_of=[limit],
    )
    goal_from_chat = await g.create_decision(
        db, title="Goals come from the chat", chosen="Intent nodes from the session", why="tickets are often missing",
        by="a", source="human", because_of=[tickets],
    )
    # Contains the word "message" but has nothing to do with a message broker.
    noise = await g.create_decision(db, title="Error message format", chosen="Plain text errors", why=None,
                                    by="a", source="human")
    return {"intent": iid, "tickets": tickets, "limit": limit, "queue": queue, "chat": goal_from_chat, "noise": noise}


async def _embed_all(db, embedder):
    total = 0
    while n := await semantic.embed_pending(db, embedder):
        total += n
    return total


async def test_embeds_new_and_changed_nodes_only(db):
    ids = await _story(db)
    e = FakeEmbedder()
    first = await _embed_all(db, e)
    assert first >= 6 and await _embed_all(db, e) == 0
    await g.update_node(db, ids["queue"], {"title": "The graph is the job list"}, reason="clearer", by="a")
    assert await _embed_all(db, e) == 1  # only the edited node
    assert await db.one("MATCH (c:Code) WHERE c.embedding IS NOT NULL RETURN count(c) AS n") == {"n": 0}


async def test_one_shared_word_gets_no_keyword_boost(db):
    ids = await _story(db)
    e = FakeEmbedder()
    await _embed_all(db, e)
    hits, mode = await semantic.hybrid_search(db, e, "message broker", limit=5)
    by_id = {h["id"]: h for h in hits}
    assert mode == "hybrid"
    assert "words" not in by_id.get(ids["noise"], {}).get("matched_by", [])  # only "message" matched
    assert any(h.get("rejected_by") == ids["queue"] for h in hits[:3])  # "broker" ~ "redis" by meaning
    hits, _ = await semantic.hybrid_search(db, e, "error message format", limit=5)
    assert hits[0]["id"] == ids["noise"] and hits[0]["matched_by"] == ["meaning", "words"]  # every word matched


async def test_ask_follows_links_from_the_matches(db):
    ids = await _story(db)
    e = FakeEmbedder()
    await _embed_all(db, e)
    v = await g.update_node(db, ids["intent"], {"title": "Capture team knowledge"}, reason="limit removed", by="pm")
    await g.drop_fact(db, ids["intent"], ids["limit"], reason="product removed the 5s limit", by="pm", until_v=v)

    r = await semantic.ask(db, e, "jira issues")
    assert r["matches"][0]["id"] == ids["tickets"]  # found by meaning: no shared words
    assert r["decisions"][0]["id"] == ids["chat"]  # the decision resting on that fact
    [goal] = r["goals"]
    assert goal["dropped"][0]["title"] == "Keep latency under 5s" and goal["dropped"][0]["in_version"] == 2

    r = await semantic.ask(db, e, "why not use a message broker")
    assert r["decisions"][0]["id"] == ids["queue"]  # reached through its rejected option
    assert r["decisions"][0]["rejected"][0]["title"] == "Redis plus a worker library"
    assert [a["decision_id"] for a in r["alerts"]] == [ids["queue"]]  # rests on the dropped fact
    text = render.ask_text(r)
    assert "Decisions involved" in text and "NEEDS REVIEW" in text and "rejected option of" in text


async def test_keyword_only_without_a_model(db):
    ids = await _story(db)
    r = await semantic.ask(db, None, "worker")
    assert r["mode"] == "keyword" and ids["queue"] in [d["id"] for d in r["decisions"]]
    assert "words only" in render.ask_text(r)


async def test_nothing_found(db):
    r = await semantic.ask(db, None, "kubernetes")
    assert r["matches"] == [] and "Nothing in the graph matches" in render.ask_text(r)


# ---- The real model: opt in with CKG_TEST_REAL_MODEL=1 (uses data/models, downloads ~67 MB once).

@pytest.mark.skipif(os.environ.get("CKG_TEST_REAL_MODEL") != "1", reason="set CKG_TEST_REAL_MODEL=1")
async def test_real_model_answers_the_questions_keyword_search_missed(db, settings):
    await _story(db)
    await g.create_decision(
        db, title="Scrub credentials before transcripts leave the machine",
        chosen="The hook redacts API keys, tokens and passwords; the server scrubs again", why="raw chats contain keys",
        by="a", source="human",
    )
    real = semantic.Embedder(settings)
    await real.start()
    assert real.ready, real.error
    await _embed_all(db, real)
    # Full questions work on their own. Bare terms carry too little meaning for a small
    # model, so they need the rephrasings Claude adds when it calls ask.
    cases = [
        ("do we depend on jira tickets?", [], "Goals come from the chat"),
        ("how do we avoid storing secrets", [], "Scrub credentials before transcripts leave the machine"),
        ("why not a separate service for the job queue", [], "The graph itself is the job list"),
        ("jira issues", ["tickets", "issue tracker"], "Goals come from the chat"),
        ("message broker", ["job queue", "Redis"], "The graph itself is the job list"),
    ]
    for question, rephrasings, decision in cases:
        r = await semantic.ask(db, real, question, rephrasings=rephrasings)
        top = [d["title"] for d in r["decisions"][:2]]
        assert decision in top, f"{question!r} + {rephrasings} -> {top}"
