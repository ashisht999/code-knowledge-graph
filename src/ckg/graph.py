"""All graph reads and writes. REST routes, MCP tools and the distiller call these.

Conventions:
- Every graph node has the :Node label plus its kind (:Decision, :Fact, ...).
- Nothing is overwritten. Editing a node snapshots the old state into a
  :Version node; ending a link sets valid_to instead of deleting it.
- Link types are validated against model.LINK_TYPES before being formatted
  into Cypher (Cypher can't take a relationship type as a parameter).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .common import iso_ago, new_id, now_iso, now_precise
from .db import DB
from .model import KINDS, KNOWLEDGE_KINDS, LINK_TYPES, USER_LINK_TYPES, CodeRef, RejectedIn

LIVE = "NOT coalesce({v}.archived, false) AND {v}.status IN ['active', 'draft']"


class GraphError(ValueError):
    pass


def _live(var: str) -> str:
    return LIVE.format(v=var)


def code_id(repo: str, path: str, symbol: str | None = None) -> str:
    return f"code:{repo}:{path}" + (f"#{symbol}" if symbol else "")


def decision_body(chosen: str, why: str | None) -> str:
    return f"Chosen: {chosen}\nWhy: {why or 'UNKNOWN (no reason was stated)'}"


# ---------------------------------------------------------------- nodes


async def create_node(
    db: DB,
    kind: str,
    title: str,
    body: str = "",
    *,
    by: str,
    source: str = "human",
    status: str | None = None,
    props: dict[str, Any] | None = None,
) -> str:
    if kind not in KINDS:
        raise GraphError(f"Unknown kind {kind!r}")
    nid = new_id(kind)
    now = now_iso()
    data = {
        "id": nid,
        "kind": kind,
        "title": title.strip()[:300],
        "body": body,
        # Anything an agent writes stays a draft until a person approves it.
        "status": status or ("draft" if source == "agent" else "active"),
        "source": source,
        "created_at": now,
        "created_by": by,
        "version": 1,
        "version_at": now,
        "version_by": by,
        "version_reason": "created",
        "fetched_count": 0,
        "used_count": 0,
        "flagged_count": 0,
        "pinned": False,
        "archived": False,
        **{k: v for k, v in (props or {}).items() if v is not None},
    }
    await db.run(f"CREATE (n:Node:{kind}) SET n = $data", {"data": data})
    return nid


async def get_node(db: DB, node_id: str) -> dict | None:
    row = await db.one("MATCH (n:Node {id: $id}) RETURN n {.*} AS n", {"id": node_id}, read=True)
    return row["n"] if row else None


async def update_node(db: DB, node_id: str, changes: dict[str, Any], *, reason: str, by: str) -> int:
    """Apply changes as a new version. The previous state is kept as a :Version."""
    changes = {k: v for k, v in changes.items() if v is not None}
    if not changes:
        raise GraphError("Nothing to change")
    row = await db.one(
        """
        MATCH (n:Node {id: $id})
        CREATE (v:Version {id: $vid, node_id: n.id, v: n.version, title: n.title, body: n.body,
                           status: n.status, chosen: n.chosen, why: n.why,
                           made_at: n.version_at, made_by: n.version_by, reason: n.version_reason})
        CREATE (n)-[:HAS_VERSION]->(v)
        SET n += $changes, n.version = n.version + 1,
            n.version_at = $now, n.version_by = $by, n.version_reason = $reason
        RETURN n.version AS version
        """,
        {"id": node_id, "vid": new_id("Version"), "changes": changes, "now": now_iso(), "by": by, "reason": reason},
    )
    if not row:
        raise GraphError(f"No node {node_id}")
    return row["version"]


async def history(db: DB, node_id: str) -> dict | None:
    row = await db.one(
        """
        MATCH (n:Node {id: $id})
        OPTIONAL MATCH (n)-[:HAS_VERSION]->(v:Version)
        WITH n, v ORDER BY v.v
        RETURN n {.*} AS node, collect(v {.*}) AS versions
        """,
        {"id": node_id},
        read=True,
    )
    if not row:
        return None
    links = await db.run(
        """
        MATCH (n:Node {id: $id})-[r]-(m:Node)
        RETURN type(r) AS type, startNode(r) = n AS outgoing, m.id AS other_id, m.kind AS other_kind,
               m.title AS other_title, r {.*} AS props
        ORDER BY r.created_at
        """,
        {"id": node_id},
        read=True,
    )
    return {"node": row["node"], "versions": row["versions"], "links": links}


async def touch(db: DB, ids: list[str], what: str) -> None:
    """Count reads. 'fetched' = returned by a query, 'used' = actually relied on."""
    if what not in ("fetched", "used") or not ids:
        return
    await db.run(
        f"""
        UNWIND $ids AS id MATCH (n:Node {{id: id}})
        SET n.{what}_count = coalesce(n.{what}_count, 0) + 1, n.last_{what}_at = $now
        """,
        {"ids": list(set(ids)), "now": now_iso()},
    )


async def feedback(
    db: DB, node_id: str, kind: str, *, by: str, note: str | None = None, source: str = "human"
) -> dict:
    node = await get_node(db, node_id)
    if not node:
        raise GraphError(f"No node {node_id}")
    if kind == "used":
        await touch(db, [node_id], "used")
    else:
        await db.run(
            """
            MATCH (n:Node {id: $id})
            SET n.flagged_count = coalesce(n.flagged_count, 0) + 1,
                n.last_flag = $kind, n.last_flag_by = $by, n.last_flag_at = $now
            """,
            {"id": node_id, "kind": kind, "by": by, "now": now_iso()},
        )
        if note:
            await add_note(db, node_id, f"Flagged {kind}: {note}", by=by, source=source)
    return {"id": node_id, "feedback": kind}


async def approve(db: DB, node_id: str, *, by: str) -> int:
    node = await get_node(db, node_id)
    if not node:
        raise GraphError(f"No node {node_id}")
    if node.get("status") != "draft":
        raise GraphError(f"{node_id} is {node.get('status')}, not a draft")
    return await update_node(db, node_id, {"status": "active", "approved_by": by}, reason=f"approved by {by}", by=by)


# ---------------------------------------------------------------- links


async def link(
    db: DB,
    from_id: str,
    to_id: str,
    type_: str,
    *,
    reason: str,
    by: str,
    props: dict[str, Any] | None = None,
    user: bool = False,
) -> bool:
    """Create a link if no active one exists. Returns False if it already existed."""
    type_ = type_.strip().upper()
    if type_ not in LINK_TYPES:
        if re.fullmatch(r"[A-Z_]{2,40}", type_):
            await db.run(
                "MERGE (p:ProposedLinkType {name: $t}) ON CREATE SET p.first_at = $now, p.count = 0 "
                "SET p.count = p.count + 1, p.last_by = $by",
                {"t": type_, "now": now_iso(), "by": by},
            )
        raise GraphError(f"Unknown link type {type_}. Allowed: {', '.join(sorted(USER_LINK_TYPES))}")
    if user and type_ not in USER_LINK_TYPES:
        raise GraphError(f"{type_} links are created by the system. Allowed: {', '.join(sorted(USER_LINK_TYPES))}")
    kinds = await db.one(
        "MATCH (a:Node {id: $a}) MATCH (b:Node {id: $b}) RETURN a.kind AS a, b.kind AS b",
        {"a": from_id, "b": to_id},
    )
    if not kinds:
        raise GraphError(f"Node not found: {from_id} or {to_id}")
    sources, targets = LINK_TYPES[type_]
    if kinds["a"] not in sources or kinds["b"] not in targets:
        raise GraphError(f"{type_} can't go from {kinds['a']} to {kinds['b']}")
    exists = await db.one(
        f"MATCH (:Node {{id: $a}})-[r:{type_}]->(:Node {{id: $b}}) WHERE r.valid_to IS NULL RETURN 1 AS x",
        {"a": from_id, "b": to_id},
    )
    if exists:
        return False
    data = {"reason": reason, "created_at": now_iso(), "created_by": by, **{k: v for k, v in (props or {}).items() if v is not None}}
    await db.run(
        f"MATCH (a:Node {{id: $a}}), (b:Node {{id: $b}}) CREATE (a)-[r:{type_}]->(b) SET r = $data",
        {"a": from_id, "b": to_id, "data": data},
    )
    return True


async def end_link(
    db: DB, from_id: str, to_id: str, type_: str, *, reason: str, by: str, extra: dict[str, Any] | None = None
) -> int:
    """Mark a link as no longer true. It stays in the graph as history."""
    if type_ not in LINK_TYPES:
        raise GraphError(f"Unknown link type {type_}")
    row = await db.one(
        f"""
        MATCH (:Node {{id: $a}})-[r:{type_}]->(:Node {{id: $b}}) WHERE r.valid_to IS NULL
        SET r.valid_to = $now, r.ended_reason = $reason, r.ended_by = $by, r += $extra
        RETURN count(r) AS n
        """,
        {"a": from_id, "b": to_id, "now": now_iso(), "reason": reason, "by": by, "extra": extra or {}},
    )
    return row["n"] if row else 0


# ---------------------------------------------------------------- code


async def ensure_code(db: DB, repo: str, path: str, symbol: str | None = None) -> str:
    cid = code_id(repo, path, symbol)
    await db.run(
        """
        MERGE (c:Node:Code {id: $id})
        ON CREATE SET c.kind = 'Code', c.repo = $repo, c.path = $path, c.symbol = $symbol,
                      c.title = $title, c.body = '', c.status = 'active', c.created_at = $now,
                      c.version = 1, c.archived = false, c.pinned = false,
                      c.fetched_count = 0, c.used_count = 0, c.flagged_count = 0
        """,
        {"id": cid, "repo": repo, "path": path, "symbol": symbol,
         "title": path + (f"#{symbol}" if symbol else ""), "now": now_iso()},
    )
    return cid


async def resolve_code(db: DB, ref: CodeRef) -> str:
    """Find or create the Code node for a path that may lack a repo or be absolute."""
    path = ref.path.strip().removeprefix("./")
    if ref.repo:
        return await ensure_code(db, ref.repo, path, ref.symbol)
    # Longest known path that the given one ends with, e.g. /Users/x/app/src/a.py -> src/a.py
    row = await db.one(
        """
        MATCH (c:Code) WHERE c.path = $p OR $p ENDS WITH '/' + c.path
        RETURN c.repo AS repo, c.path AS path ORDER BY size(c.path) DESC LIMIT 1
        """,
        {"p": path},
    )
    if row:
        return await ensure_code(db, row["repo"], row["path"], ref.symbol)
    return await ensure_code(db, "unknown", path, ref.symbol)


async def code_ids_for_path(db: DB, path: str, repo: str | None = None, symbol: str | None = None) -> list[str]:
    rows = await db.run(
        """
        MATCH (c:Code)
        WHERE (c.path = $p OR $p ENDS WITH '/' + c.path OR c.path ENDS WITH '/' + $p)
          AND ($repo IS NULL OR c.repo = $repo)
          AND ($symbol IS NULL OR c.symbol IS NULL OR c.symbol = $symbol)
        RETURN c.id AS id
        """,
        {"p": path.strip().removeprefix("./"), "repo": repo, "symbol": symbol},
        read=True,
    )
    return [r["id"] for r in rows]


# ---------------------------------------------------------------- sessions and edits


async def upsert_session(
    db: DB,
    session_id: str,
    *,
    repo: str,
    branch: str | None,
    author: str | None,
    title: str | None = None,
    raw_path: str | None = None,
    repo_root: str | None = None,
    ended: bool = False,
    transcript_uploaded: bool = False,
) -> None:
    now = now_iso()
    extra: dict[str, Any] = {}
    if title:
        extra["title"] = title
    if raw_path:
        extra["raw_path"] = raw_path
    if repo_root:
        extra["repo_root"] = repo_root
    if ended:
        extra["ended"] = True
    if transcript_uploaded:
        extra["distill_status"] = "pending"
        extra["last_ingested_at"] = now
    await db.run(
        """
        MERGE (s:Node:Session {id: $id})
        ON CREATE SET s.kind = 'Session', s.title = 'Session ' + left($id, 8), s.body = '',
                      s.status = 'active', s.created_at = $now, s.version = 1, s.archived = false,
                      s.pinned = false, s.fetched_count = 0, s.used_count = 0, s.flagged_count = 0,
                      s.distill_status = 'open', s.distilled_upto = 0, s.attempts = 0, s.ended = false
        SET s.repo = $repo, s.branch = $branch, s.author = coalesce($author, s.author),
            s.last_activity_at = $now, s += $extra
        """,
        {"id": session_id, "repo": repo, "branch": branch, "author": author, "now": now, "extra": extra},
    )


async def _merge_change(
    db: DB, session_id: str, cid: str, *, author: str | None, tool: str | None = None, count: int | None = None
) -> int:
    """One Change node per (session, file). count=None adds one edit; a number
    raises the edit count to at least that (idempotent for re-uploads)."""
    row = await db.one(
        """
        MATCH (s:Session {id: $sid}), (c:Code {id: $cid})
        MERGE (ch:Node:Change {id: $chg})
        ON CREATE SET ch.kind = 'Change', ch.title = 'edited ' + c.path, ch.body = '', ch.path = c.path,
                      ch.status = 'active', ch.created_at = $now, ch.created_by = $by, ch.version = 1,
                      ch.archived = false, ch.pinned = false, ch.edits = 0,
                      ch.fetched_count = 0, ch.used_count = 0, ch.flagged_count = 0
        MERGE (s)-[:MADE]->(ch)
        MERGE (ch)-[:TOUCHES]->(c)
        WITH ch, CASE WHEN $n IS NULL THEN ch.edits + 1 WHEN ch.edits < $n THEN $n ELSE ch.edits END AS edits
        // last_at only moves on a real new edit, so re-uploading a transcript
        // doesn't look like unsaved work to the capture check.
        WITH ch, edits, CASE WHEN edits > ch.edits THEN $now ELSE ch.last_at END AS last_at
        SET ch.edits = edits, ch.last_at = last_at, ch.tool = coalesce($tool, ch.tool)
        RETURN edits
        """,
        {"sid": session_id, "cid": cid, "chg": "chg_" + hashlib.sha1(f"{session_id}|{cid}".encode()).hexdigest()[:12],
         "now": now_precise(), "by": author or "unknown", "tool": tool, "n": count},
    )
    return row["edits"] if row else 0


async def record_change(
    db: DB, *, session_id: str, repo: str, branch: str | None, path: str, tool: str, author: str | None
) -> dict:
    """Count one edit. Returns decisions on the file the first time this session
    touches it, so the hook can show them to Claude right then."""
    await upsert_session(db, session_id, repo=repo, branch=branch, author=author)
    cid = await ensure_code(db, repo, path)
    first = await _merge_change(db, session_id, cid, author=author, tool=tool) == 1
    decisions = await decisions_for_code(db, await code_ids_for_path(db, path, repo), limit=5) if first else []
    alerts = await dropped_fact_alerts(db, [d["id"] for d in decisions]) if decisions else []
    return {"code_id": cid, "first_touch": first, "decisions": decisions, "alerts": alerts}


async def sync_changes(
    db: DB, *, session_id: str, repo: str, branch: str | None, author: str | None, counts: dict[str, int]
) -> None:
    """Record the edits found in an uploaded transcript, so sessions run without the
    edit hook (or imported later) still get their Change nodes."""
    await upsert_session(db, session_id, repo=repo, branch=branch, author=author)
    for path, n in counts.items():
        await _merge_change(db, session_id, await ensure_code(db, repo, path), author=author, count=n)


async def session_decisions(db: DB, session_id: str) -> list[dict]:
    """Decisions an earlier distill run already took from this session."""
    return await db.run(
        f"""
        MATCH (d:Decision)-[:FROM_SESSION]->(:Session {{id: $id}}) WHERE {_live('d')}
        RETURN d.id AS id, d.title AS title, d.chosen AS chosen, d.why AS why
        """,
        {"id": session_id},
        read=True,
    )


async def recent_sessions(db: DB, *, limit: int = 30) -> list[dict]:
    rows = await db.run(
        """
        MATCH (s:Session)
        OPTIONAL MATCH (s)-[:MADE]->(ch:Change)
        WITH s, count(ch) AS files
        RETURN s {.id, .title, .repo, .branch, .author, .distill_status, .last_activity_at, .error} AS s, files
        ORDER BY s.last_activity_at DESC LIMIT $limit
        """,
        {"limit": limit},
        read=True,
    )
    return [{**r["s"], "files": r["files"]} for r in rows]


async def pending_sessions(db: DB, *, settle_minutes: float, limit: int = 5) -> list[dict]:
    rows = await db.run(
        """
        MATCH (s:Session)
        WHERE (s.distill_status = 'pending' AND (s.ended OR s.last_ingested_at < $settled))
           OR (s.distill_status = 'error' AND s.attempts < 3 AND s.last_attempt_at < $retry)
        RETURN s {.*} AS s ORDER BY s.last_ingested_at LIMIT $limit
        """,
        {"settled": iso_ago(settle_minutes / 1440), "retry": iso_ago(10 / 1440), "limit": limit},
        read=True,
    )
    return [r["s"] for r in rows]


async def requeue_raw_only(db: DB) -> int:
    row = await db.one(
        "MATCH (s:Session {distill_status: 'raw_only'}) SET s.distill_status = 'pending', s.ended = true "
        "RETURN count(s) AS n"
    )
    return row["n"] if row else 0


async def set_distill_state(db: DB, session_id: str, status: str, **fields: Any) -> None:
    await db.run(
        """
        MATCH (s:Session {id: $id})
        SET s.distill_status = $status, s.last_attempt_at = $now, s += $fields
        """,
        {"id": session_id, "status": status, "now": now_iso(), "fields": {k: v for k, v in fields.items() if v is not None}},
    )


async def session_code_paths(db: DB, session_id: str) -> list[str]:
    rows = await db.run(
        "MATCH (:Session {id: $id})-[:MADE]->(:Change)-[:TOUCHES]->(c:Code) RETURN DISTINCT c.path AS path",
        {"id": session_id},
        read=True,
    )
    return [r["path"] for r in rows]


# ---------------------------------------------------------------- intents and facts


async def create_intent(
    db: DB, title: str, statement: str, *, by: str, source: str, session_id: str | None = None
) -> str:
    iid = await create_node(db, "Intent", title, statement, by=by, source=source)
    if session_id:
        await link(db, session_id, iid, "WORKED_ON", reason="session worked on this intent", by=by)
        await link(db, iid, session_id, "FROM_SESSION", reason="captured from session", by=by)
    return iid


async def add_fact(
    db: DB,
    intent_id: str,
    statement: str,
    *,
    fact_kind: str,
    by: str,
    source: str,
    since_v: int,
    session_id: str | None = None,
    evidence: list[str] | None = None,
) -> str:
    fid = await create_node(
        db, "Fact", statement, statement, by=by, source=source,
        props={"fact_kind": fact_kind, "session_id": session_id, "evidence": evidence or []},
    )
    await link(db, intent_id, fid, "HAS_FACT", reason="stated in the intent", by=by, props={"since_v": since_v})
    if session_id:
        await link(db, fid, session_id, "FROM_SESSION", reason="captured from session", by=by)
    return fid


async def drop_fact(db: DB, intent_id: str, fact_id: str, *, reason: str, by: str, until_v: int) -> int:
    return await end_link(db, intent_id, fact_id, "HAS_FACT", reason=reason, by=by, extra={"until_v": until_v})


async def intent_with_facts(db: DB, intent_id: str) -> dict | None:
    row = await db.one(
        """
        MATCH (i:Intent {id: $id})
        CALL (i) {
          OPTIONAL MATCH (i)-[h:HAS_FACT]->(f:Fact) WHERE h.valid_to IS NULL AND NOT f.archived
          RETURN collect(f {.id, .title, .fact_kind}) AS facts
        }
        RETURN i {.id, .title, .body, .version, .status, .version_reason, .version_by, .version_at, .created_by, .source} AS intent, facts
        """,
        {"id": intent_id},
        read=True,
    )
    return {**row["intent"], "facts": row["facts"]} if row else None


async def prior_intent(db: DB, *, session_id: str, repo: str, branch: str | None) -> dict | None:
    """The intent this session continues: its own, else the latest on the same feature branch."""
    row = await db.one(
        "MATCH (:Session {id: $sid})-[:WORKED_ON]->(i:Intent) RETURN i.id AS id ORDER BY i.created_at DESC LIMIT 1",
        {"sid": session_id},
        read=True,
    )
    if not row and branch and branch not in ("main", "master", "develop", "dev", "trunk", "HEAD"):
        row = await db.one(
            """
            MATCH (s:Session {repo: $repo, branch: $branch})-[:WORKED_ON]->(i:Intent)
            WHERE s.id <> $sid AND NOT i.archived
            RETURN i.id AS id ORDER BY s.last_activity_at DESC LIMIT 1
            """,
            {"repo": repo, "branch": branch, "sid": session_id},
            read=True,
        )
    return await intent_with_facts(db, row["id"]) if row else None


# ---------------------------------------------------------------- decisions


async def create_decision(
    db: DB,
    *,
    title: str,
    chosen: str,
    why: str | None,
    by: str,
    source: str,
    rejected: list[RejectedIn] = (),
    code: list[CodeRef] = (),
    because_of: list[str] = (),
    depends_on: list[str] = (),
    supersedes: list[tuple[str, str]] = (),
    session_id: str | None = None,
    evidence: list[str] | None = None,
    why_status: str | None = None,
) -> str:
    why_status = why_status or ("stated" if why else "unknown")
    did = await create_node(
        db, "Decision", title, decision_body(chosen, why), by=by, source=source,
        props={"chosen": chosen, "why": why, "why_status": why_status, "session_id": session_id,
               "evidence": evidence or []},
    )
    for r in rejected:
        oid = await create_node(db, "Option", r.option, r.why or "", by=by, source=source)
        await link(db, did, oid, "REJECTED", reason=r.why or "rejected", by=by)
    for ref in code:
        cid = await resolve_code(db, ref)
        await link(db, cid, did, "IMPLEMENTS", reason="this code carries out the decision", by=by)
    for target in because_of:
        await link(db, did, target, "BECAUSE_OF", reason="decision rests on this", by=by)
    for target in depends_on:
        await link(db, did, target, "DEPENDS_ON", reason="builds on this decision", by=by)
    for old_id, reason in supersedes:
        await supersede(db, did, old_id, reason=reason, by=by)
    if session_id:
        await link(db, did, session_id, "FROM_SESSION", reason="captured from session", by=by)
    return did


async def supersede(db: DB, new_id_: str, old_id: str, *, reason: str, by: str) -> None:
    await link(db, new_id_, old_id, "SUPERSEDES", reason=reason, by=by)
    await update_node(db, old_id, {"status": "superseded", "superseded_by": new_id_},
                      reason=f"superseded by {new_id_}: {reason}", by=by)


# Everything about one decision `d`: its code, reasons, rejected options, notes,
# dependencies and what it replaced. Shared by the per-file and per-question views.
_DECISION_DETAILS = """
        CALL (d) {
          OPTIONAL MATCH (c:Code)-[i:IMPLEMENTS]->(d) WHERE i.valid_to IS NULL
          RETURN collect(DISTINCT c.path + coalesce('#' + c.symbol, '')) AS code
        }
        CALL (d) {
          OPTIONAL MATCH (d)-[b:BECAUSE_OF]->(f:Node) WHERE b.valid_to IS NULL
          RETURN collect(f {.id, .kind, .title}) AS reasons
        }
        CALL (d) {
          OPTIONAL MATCH (d)-[:REJECTED]->(o:Option)
          RETURN collect(o {.title, .body}) AS rejected
        }
        CALL (d) {
          OPTIONAL MATCH (n:Node)-[:ABOUT]->(d) WHERE NOT n.archived
          RETURN collect(n {.id, .kind, .title, .body, .url, .at}) AS notes
        }
        CALL (d) {
          OPTIONAL MATCH (d)-[r:DEPENDS_ON]->(x:Decision) WHERE r.valid_to IS NULL
          RETURN collect(x {.id, .title, .status}) AS depends_on
        }
        CALL (d) {
          OPTIONAL MATCH (d)-[:SUPERSEDES]->(old:Decision)
          RETURN collect(old {.id, .title, .chosen}) AS replaced
        }
        RETURN d {.id, .title, .chosen, .why, .why_status, .status, .used_count, .flagged_count,
                  .last_flag, .created_at, .created_by, .source, .superseded_by, .approved_by,
                  .version, .version_by, .version_at, .version_reason} AS d,
               code, reasons, rejected, notes, depends_on, replaced
"""


def _decision_rows(rows: list[dict]) -> list[dict]:
    return [{**r["d"], **{k: r[k] for k in ("code", "reasons", "rejected", "notes", "depends_on", "replaced")}}
            for r in rows]


async def decisions_for_code(db: DB, code_ids: list[str], *, limit: int = 8) -> list[dict]:
    if not code_ids:
        return []
    rows = await db.run(
        f"""
        MATCH (c:Code)-[i:IMPLEMENTS]->(d:Decision)
        WHERE c.id IN $ids AND i.valid_to IS NULL AND {_live('d')}
        WITH DISTINCT d
        {_DECISION_DETAILS}
        ORDER BY CASE d.status WHEN 'active' THEN 0 ELSE 1 END, d.flagged_count, d.used_count DESC, d.created_at DESC
        LIMIT $limit
        """,
        {"ids": code_ids, "limit": limit},
        read=True,
    )
    return _decision_rows(rows)


async def decisions_by_id(db: DB, ids: list[str]) -> list[dict]:
    """Full detail for these decisions, in the order given. Superseded ones are
    included on purpose: questions are often about why something changed."""
    if not ids:
        return []
    rows = await db.run(
        f"MATCH (d:Decision) WHERE d.id IN $ids AND NOT d.archived {_DECISION_DETAILS}",
        {"ids": ids},
        read=True,
    )
    order = {i: n for n, i in enumerate(ids)}
    return sorted(_decision_rows(rows), key=lambda d: order[d["id"]])


async def dropped_fact_alerts(db: DB, decision_ids: list[str] | None = None) -> list[dict]:
    """Live decisions that still rest on a fact which was later dropped from its intent."""
    return await db.run(
        f"""
        MATCH (i:Intent)-[hf:HAS_FACT]->(f:Fact)<-[b:BECAUSE_OF]-(d:Decision)
        WHERE hf.valid_to IS NOT NULL AND b.valid_to IS NULL AND {_live('d')}
          AND ($ids IS NULL OR d.id IN $ids)
          AND NOT EXISTS {{ MATCH (:Intent)-[h2:HAS_FACT]->(f) WHERE h2.valid_to IS NULL }}
        RETURN d.id AS decision_id, d.title AS decision, f.id AS fact_id, f.title AS fact,
               i.id AS intent_id, i.title AS intent, hf.ended_reason AS dropped_reason,
               hf.valid_to AS dropped_at, hf.until_v AS dropped_in_version
        ORDER BY hf.valid_to DESC
        """,
        {"ids": decision_ids},
        read=True,
    )


async def resolve_alert(db: DB, decision_id: str, fact_id: str, *, reason: str, by: str) -> int:
    """The decision no longer rests on the dropped fact (someone reviewed it)."""
    return await end_link(db, decision_id, fact_id, "BECAUSE_OF", reason=reason, by=by)


# ---------------------------------------------------------------- notes


async def add_note(
    db: DB, target_id: str, text: str, *, by: str, media_url: str | None = None, at: str | None = None,
    source: str = "human",
) -> str:
    kind = "Media" if media_url else "Note"
    title = text.strip().splitlines()[0][:80] if text.strip() else (media_url or "note")
    nid = await create_node(db, kind, title, text, by=by, source=source, props={"url": media_url, "at": at})
    await link(db, nid, target_id, "ABOUT", reason="note about this", by=by)
    return nid


# ---------------------------------------------------------------- reading


async def intents_for_code(db: DB, code_ids: list[str], *, limit: int = 3) -> list[dict]:
    if not code_ids:
        return []
    rows = await db.run(
        """
        MATCH (c:Code)<-[:TOUCHES]-(:Change)<-[:MADE]-(s:Session)-[:WORKED_ON]->(i:Intent)
        WHERE c.id IN $ids AND NOT i.archived
        WITH i, max(s.last_activity_at) AS last
        ORDER BY last DESC LIMIT $limit
        CALL (i) {
          OPTIONAL MATCH (i)-[h:HAS_FACT]->(f:Fact) WHERE h.valid_to IS NULL AND NOT f.archived
          RETURN collect(f {.id, .title}) AS facts
        }
        RETURN i {.id, .title, .body, .version, .status, .version_reason, .version_by, .version_at, .created_by, .source} AS intent, facts, last
        """,
        {"ids": code_ids, "limit": limit},
        read=True,
    )
    return [{**r["intent"], "facts": r["facts"], "last_worked": r["last"]} for r in rows]


_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
# Words too common to require when every word must match.
_COMMON = frozenset(
    "a an and are as at be by can could did do does for from had has have how i if in into is it its of on or "
    "our should so that the their them then there these this to was we were what when where which who why will "
    "with would you your".split()
)


def _all_words_query(q: str) -> str:
    words = [w for w in re.findall(r"\w+", q.lower()) if w not in _COMMON]
    return " AND ".join(words)


async def search(
    db: DB, q: str, *, limit: int = 10, include_archived: bool = False, match_all: bool = False
) -> list[dict]:
    """Keyword search. match_all=True returns only nodes containing every meaningful
    word of q; hybrid search uses it so coincidental single-word hits don't win."""
    q = _all_words_query(q) if match_all else _LUCENE_SPECIAL.sub(r"\\\1", q.strip())
    if not q:
        return []
    rows = await db.run(
        """
        CALL db.index.fulltext.queryNodes('node_text', $q) YIELD node, score
        WHERE node.kind IN $kinds AND ($archived OR NOT node.archived)
        WITH node, score ORDER BY score DESC LIMIT $limit
        // A rejected option means little without the decision that rejected it.
        OPTIONAL MATCH (d:Decision)-[:REJECTED]->(node)
        RETURN node {.id, .kind, .title, .body, .status, .flagged_count, .version,
                     rejected_by: d.id, rejected_by_title: d.title} AS n, score
        ORDER BY score DESC
        """,
        {"q": q, "kinds": sorted(KNOWLEDGE_KINDS | {"Code"}), "archived": include_archived, "limit": limit},
        read=True,
    )
    return [{**r["n"], "score": round(r["score"], 3)} for r in rows]


async def get_context(
    db: DB,
    *,
    path: str | None = None,
    repo: str | None = None,
    symbol: str | None = None,
    query: str | None = None,
    limit: int = 8,
) -> dict:
    out: dict[str, Any] = {"decisions": [], "intents": [], "alerts": [], "matches": []}
    if path:
        ids = await code_ids_for_path(db, path, repo, symbol)
        out["decisions"] = await decisions_for_code(db, ids, limit=limit)
        out["intents"] = await intents_for_code(db, ids)
        out["alerts"] = await dropped_fact_alerts(db, [d["id"] for d in out["decisions"]])
    if query:
        out["matches"] = await search(db, query, limit=limit)
    await touch(
        db,
        [d["id"] for d in out["decisions"]] + [i["id"] for i in out["intents"]] + [m["id"] for m in out["matches"]],
        "fetched",
    )
    return out


async def session_start_context(db: DB, *, repo: str, branch: str | None, files: list[str]) -> dict:
    intents: list[dict] = []
    if branch and branch not in ("main", "master", "develop", "dev", "trunk", "HEAD"):
        rows = await db.run(
            """
            MATCH (s:Session {repo: $repo, branch: $branch})-[:WORKED_ON]->(i:Intent)
            WHERE NOT i.archived
            WITH i, max(s.last_activity_at) AS last ORDER BY last DESC LIMIT 2
            RETURN i.id AS id
            """,
            {"repo": repo, "branch": branch},
            read=True,
        )
        intents = [x for r in rows if (x := await intent_with_facts(db, r["id"]))]
    ids: list[str] = []
    for f in files[:30]:
        ids += await code_ids_for_path(db, f, repo)
    decisions = await decisions_for_code(db, ids, limit=6)
    alerts = await dropped_fact_alerts(db, [d["id"] for d in decisions])
    await touch(db, [d["id"] for d in decisions] + [i["id"] for i in intents], "fetched")
    return {"intents": intents, "decisions": decisions, "alerts": alerts}


async def neighborhood(db: DB, node_id: str, *, depth: int = 2, max_nodes: int = 150) -> dict:
    depth = max(1, min(int(depth), 3))
    row = await db.one(
        f"""
        MATCH (n:Node {{id: $id}})
        OPTIONAL MATCH (n)-[*1..{depth}]-(m:Node)
        WITH n, collect(DISTINCT m)[..$max] AS ms
        WITH [n] + ms AS nodes
        UNWIND nodes AS a
        OPTIONAL MATCH (a)-[r]->(b:Node) WHERE b IN nodes
        RETURN collect(DISTINCT a {{.id, .kind, .title, .status, .archived, .flagged_count}}) AS nodes,
               collect(DISTINCT CASE WHEN r IS NULL THEN null ELSE
                 {{source: a.id, target: b.id, type: type(r), ended: r.valid_to IS NOT NULL, reason: r.reason}}
               END) AS edges
        """,
        {"id": node_id, "max": max_nodes},
        read=True,
    )
    return row or {"nodes": [], "edges": []}


async def overview(db: DB, *, limit: int = 80) -> dict:
    row = await db.one(
        """
        MATCH (n:Node) WHERE n.kind IN ['Intent', 'Fact', 'Decision', 'Option', 'Note', 'Media', 'Code']
          AND NOT n.archived
        WITH n ORDER BY coalesce(n.version_at, n.created_at) DESC LIMIT $limit
        WITH collect(n) AS nodes
        UNWIND nodes AS a
        OPTIONAL MATCH (a)-[r]->(b:Node) WHERE b IN nodes
        RETURN collect(DISTINCT a {.id, .kind, .title, .status, .archived, .flagged_count}) AS nodes,
               collect(DISTINCT CASE WHEN r IS NULL THEN null ELSE
                 {source: a.id, target: b.id, type: type(r), ended: r.valid_to IS NOT NULL, reason: r.reason}
               END) AS edges
        """,
        {"limit": limit},
        read=True,
    )
    return row or {"nodes": [], "edges": []}


# ---------------------------------------------------------------- cleanup


async def archive(db: DB, *, months: float = 6, dry_run: bool = True, by: str = "system") -> list[dict]:
    """Mark-and-sweep. Anything reachable from live code, a pinned node or a node
    used recently is kept; the rest of the knowledge nodes are archived (never deleted)."""
    candidates = await db.run(
        """
        MATCH (root:Node)
        WHERE (root:Code AND NOT coalesce(root.deleted, false))
           OR root.pinned
           OR coalesce(root.last_used_at, root.created_at) >= $cutoff
        OPTIONAL MATCH p = (root)-[:IMPLEMENTS|BECAUSE_OF|DEPENDS_ON|REJECTED|HAS_FACT*0..6]->(live:Node)
        WHERE all(r IN relationships(p) WHERE r.valid_to IS NULL)
        WITH collect(DISTINCT live) AS lives
        CALL (lives) {
          UNWIND lives AS l OPTIONAL MATCH (x:Node)-[:ABOUT]->(l) RETURN collect(DISTINCT x) AS notes
        }
        CALL (lives) {
          UNWIND lives AS l OPTIONAL MATCH (i:Intent)-[h:HAS_FACT]->(l) WHERE h.valid_to IS NULL
          RETURN collect(DISTINCT i) AS intents
        }
        WITH lives + notes + intents AS keep
        MATCH (n:Node) WHERE n.kind IN $kinds AND NOT n.archived AND NOT n IN keep
        RETURN n.id AS id, n.kind AS kind, n.title AS title,
               coalesce(n.last_used_at, n.created_at) AS last_seen
        """,
        {"cutoff": iso_ago(months * 30), "kinds": sorted(KNOWLEDGE_KINDS)},
    )
    if not dry_run and candidates:
        await db.run(
            "UNWIND $ids AS id MATCH (n:Node {id: id}) "
            "SET n.archived = true, n.archived_at = $now, n.archived_by = $by",
            {"ids": [c["id"] for c in candidates], "now": now_iso(), "by": by},
        )
    return candidates
