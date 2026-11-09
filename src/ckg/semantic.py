"""Question answering over the graph (graph RAG), using a small local embedding model.

The model is loaded only by the running server, in the background, and never by
the hooks or CLI commands. Until it is ready (or if it fails to load), search
falls back to keywords. Claude in the developer's session does the "generation"
step: ask() only finds and returns the relevant connected part of the graph.

  question --> keyword hits + meaning hits (vector index) --> best starting nodes
           --> follow links: reasons, rejected options, dependencies, notes,
               goal versions and dropped facts --> one compact context for Claude
"""

from __future__ import annotations

import asyncio
import logging

from . import graph
from .config import Settings
from .db import DB
from .model import KNOWLEDGE_KINDS

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        from fastembed import TextEmbedding  # heavy import: only ever in the server process

        model = TextEmbedding(self.settings.embed_model, cache_dir=str(self.settings.model_dir))
        dim = len(next(iter(model.query_embed(["ok"]))))
        if dim != self.settings.embed_dim:
            raise ValueError(f"{self.settings.embed_model} makes {dim}-d vectors but CKG_EMBED_DIM is "
                             f"{self.settings.embed_dim}; the vector index must match")
        self._model = model

    async def start(self) -> None:
        try:
            await asyncio.to_thread(self.load)
            log.info("Semantic search ready (%s)", self.settings.embed_model)
        except Exception as e:  # e.g. no network on the first download
            self.error = str(e)
            log.warning("Semantic search unavailable, using keyword search only: %s", e)

    async def passages(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(lambda: [v.tolist() for v in self._model.passage_embed(texts)])

    async def query(self, text: str) -> list[float]:
        return await asyncio.to_thread(lambda: next(iter(self._model.query_embed([text]))).tolist())


def node_text(kind: str, title: str, body: str | None, parent: str | None = None) -> str:
    # A rejected option means little alone ("Redis + arq"), so embed it with its decision.
    head = f'Rejected option of decision "{parent}"' if parent else kind
    return f"{head}: {title}\n{body or ''}"[:2000]


async def embed_pending(db: DB, embedder: Embedder, *, limit: int = 64) -> int:
    """Embed knowledge nodes that are new or changed since they were last embedded."""
    rows = await db.run(
        """
        MATCH (n:Node) WHERE n.kind IN $kinds AND NOT n.archived
          AND (n.embedding IS NULL OR n.embedded_version <> n.version)
        OPTIONAL MATCH (d:Decision)-[:REJECTED]->(n)
        RETURN n.id AS id, n.kind AS kind, n.title AS title, n.body AS body, n.version AS v, d.title AS parent
        LIMIT $limit
        """,
        {"kinds": sorted(KNOWLEDGE_KINDS), "limit": limit},
        read=True,
    )
    if not rows:
        return 0
    vectors = await embedder.passages([node_text(r["kind"], r["title"], r["body"], r["parent"]) for r in rows])
    await db.run(
        "UNWIND $rows AS r MATCH (n:Node {id: r.id}) SET n.embedding = r.vec, n.embedded_version = r.v",
        {"rows": [{"id": r["id"], "v": r["v"], "vec": vec} for r, vec in zip(rows, vectors)]},
    )
    return len(rows)


async def embed_forever(db: DB, embedder: Embedder, stop: asyncio.Event, *, interval: float = 5) -> None:
    while not stop.is_set():
        if embedder.ready:
            try:
                while await embed_pending(db, embedder) == 64:
                    pass
            except Exception:
                log.exception("Embedding pass failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except TimeoutError:
            pass


async def vector_search(db: DB, vector: list[float], *, limit: int) -> list[dict]:
    rows = await db.run(
        """
        CALL db.index.vector.queryNodes('node_embedding', $k, $vec) YIELD node, score
        WHERE node.kind IN $kinds AND NOT node.archived
        OPTIONAL MATCH (d:Decision)-[:REJECTED]->(node)
        RETURN node {.id, .kind, .title, .body, .status, .flagged_count, .version,
                     rejected_by: d.id, rejected_by_title: d.title} AS n, score
        ORDER BY score DESC LIMIT $limit
        """,
        {"k": limit * 3, "vec": vector, "kinds": sorted(KNOWLEDGE_KINDS), "limit": limit},
        read=True,
    )
    return [{**r["n"], "score": round(r["score"], 3)} for r in rows]


# Reciprocal rank fusion: a node ranked high by either method rises; one found by
# both rises most. Meaning counts more than shared words, since a keyword hit can
# be pure coincidence ("message broker" matching any text with "message").
_RRF_K, _W_MEANING, _W_KEYWORD = 60, 1.0, 0.6


async def hybrid_search(db: DB, embedder: Embedder | None, q: str, *, limit: int = 10) -> tuple[list[dict], str]:
    if not (embedder and embedder.ready):
        return await graph.search(db, q, limit=limit), "keyword"
    meaning = await vector_search(db, await embedder.query(q), limit=limit * 2)
    # Only hits containing every meaningful word: a match on one shared word ("message")
    # is often coincidence, and would push aside what the meaning search found.
    keyword = await graph.search(db, q, limit=limit * 2, match_all=True)
    fused: dict[str, dict] = {}
    for weight, how, results in ((_W_MEANING, "meaning", meaning), (_W_KEYWORD, "words", keyword)):
        for rank, r in enumerate(results):
            hit = fused.setdefault(r["id"], {**r, "rank_score": 0.0, "matched_by": []})
            hit["rank_score"] += weight / (_RRF_K + rank)
            hit["matched_by"].append(how)
    ranked = sorted(fused.values(), key=lambda h: h["rank_score"], reverse=True)
    return ranked[:limit], "hybrid"


async def multi_search(
    db: DB, embedder: Embedder | None, queries: list[str], *, limit: int
) -> tuple[list[dict], str]:
    """Search each phrasing and merge the rankings. A small local model understands a
    full question well but a bare term ("jira issues") poorly, so the caller (Claude)
    can add rephrasings in other words ("tickets", "issue tracker")."""
    fused: dict[str, dict] = {}
    mode = "keyword"
    for q in dict.fromkeys(q.strip() for q in queries if q and q.strip()):
        hits, mode = await hybrid_search(db, embedder, q, limit=limit * 2)
        for rank, h in enumerate(hits):
            hit = fused.setdefault(h["id"], {**h, "rank_score": 0.0, "matched_by": []})
            hit["rank_score"] += 1 / (_RRF_K + rank)
            hit["matched_by"] = sorted(set(hit["matched_by"]) | set(h.get("matched_by") or ["words"]))
    return sorted(fused.values(), key=lambda h: h["rank_score"], reverse=True)[:limit], mode


async def ask(
    db: DB, embedder: Embedder | None, question: str, *, rephrasings: list[str] = (), entries: int = 5
) -> dict:
    hits, mode = await multi_search(db, embedder, [question, *rephrasings], limit=entries)
    ids = [h["id"] for h in hits]
    # From each starting node, the decisions it explains: itself, the decision that
    # rejected an option, decisions resting on a fact or goal, or what a note is about.
    rows = await db.run(
        """
        UNWIND range(0, size($ids) - 1) AS i
        MATCH (n:Node {id: $ids[i]})
        RETURN i,
          [x IN [n] WHERE x:Decision | x.id]
            + [(d:Decision)-[:REJECTED]->(n) | d.id]
            + [(d:Decision)-[b:BECAUSE_OF]->(n) WHERE b.valid_to IS NULL | d.id]
            + [(n)-[:ABOUT]->(d:Decision) | d.id] AS ds,
          [x IN [n] WHERE x:Intent | x.id] + [(g:Intent)-[:HAS_FACT]->(n) | g.id] AS gs
        ORDER BY i
        """,
        {"ids": ids},
        read=True,
    )
    decision_ids = list(dict.fromkeys(d for r in rows for d in r["ds"] if d))[:8]
    intent_ids = list(dict.fromkeys(g for r in rows for g in r["gs"] if g))[:3]
    decisions = await graph.decisions_by_id(db, decision_ids)
    goals = [g for g in [await goal_story(db, i) for i in intent_ids] if g]
    alerts = await graph.dropped_fact_alerts(db, [d["id"] for d in decisions]) if decisions else []
    await graph.touch(db, ids + decision_ids + intent_ids, "fetched")
    return {"question": question, "mode": mode, "matches": hits, "decisions": decisions, "goals": goals,
            "alerts": alerts}


async def goal_story(db: DB, intent_id: str) -> dict | None:
    """A goal with its current facts, the facts it dropped (with why), and how it changed."""
    h = await graph.history(db, intent_id)
    if not h:
        return None
    facts, dropped = [], []
    for link in h["links"]:
        if link["type"] != "HAS_FACT" or not link["outgoing"]:
            continue
        p = link["props"]
        if p.get("valid_to"):
            dropped.append({"id": link["other_id"], "title": link["other_title"], "reason": p.get("ended_reason"),
                            "in_version": p.get("until_v")})
        else:
            facts.append({"id": link["other_id"], "title": link["other_title"]})
    n = h["node"]
    versions = [{"v": v["v"], "title": v["title"], "reason": v.get("reason"), "by": v.get("made_by"),
                 "at": v.get("made_at")} for v in h["versions"]]
    versions.append({"v": n.get("version", 1), "title": n["title"], "reason": n.get("version_reason"),
                     "by": n.get("version_by"), "at": n.get("version_at")})
    return {"id": n["id"], "title": n["title"], "body": n.get("body"), "status": n.get("status"),
            "facts": facts, "dropped": dropped, "versions": versions}
