"""The fixed vocabulary of the graph: node kinds, link types and API inputs.

Node kinds and link types are a closed set on purpose. If Claude could invent
types freely the graph would fill with synonyms (RELATES_TO, IS_RELATED, ...)
and queries would silently miss things. New types go through PROPOSED first.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

KINDS = frozenset(
    {"Intent", "Fact", "Decision", "Option", "Code", "Note", "Media", "Session", "Change", "Ticket"}
)
# Kinds that hold knowledge (as opposed to raw activity like sessions and edits).
KNOWLEDGE_KINDS = frozenset({"Intent", "Fact", "Decision", "Option", "Note", "Media"})
ANY = KINDS

# type -> (allowed source kinds, allowed target kinds)
LINK_TYPES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "HAS_FACT": (frozenset({"Intent"}), frozenset({"Fact"})),
    "BECAUSE_OF": (frozenset({"Decision"}), frozenset({"Fact", "Intent", "Note", "Media", "Decision"})),
    "DEPENDS_ON": (frozenset({"Decision"}), frozenset({"Decision"})),
    "SUPERSEDES": (frozenset({"Decision", "Fact"}), frozenset({"Decision", "Fact"})),
    "REJECTED": (frozenset({"Decision"}), frozenset({"Option"})),
    "IMPLEMENTS": (frozenset({"Code"}), frozenset({"Decision"})),
    "CONFLICTS_WITH": (frozenset({"Decision"}), frozenset({"Decision"})),
    "ABOUT": (frozenset({"Note", "Media"}), ANY),
    "WORKED_ON": (frozenset({"Session"}), frozenset({"Intent"})),
    "MADE": (frozenset({"Session"}), frozenset({"Change"})),
    "TOUCHES": (frozenset({"Change"}), frozenset({"Code"})),
    "FROM_SESSION": (KNOWLEDGE_KINDS, frozenset({"Session"})),
    "CONTINUES": (frozenset({"Intent"}), frozenset({"Intent"})),
    "TRACKED_IN": (frozenset({"Intent", "Decision"}), frozenset({"Ticket"})),
    "RELATED_TO": (ANY, ANY),
}

# Links people and Claude may create through the link tool. The rest are
# written by the system as a side effect of other operations.
USER_LINK_TYPES = frozenset(
    {"BECAUSE_OF", "DEPENDS_ON", "SUPERSEDES", "CONFLICTS_WITH", "IMPLEMENTS", "ABOUT", "CONTINUES", "TRACKED_IN", "RELATED_TO"}
)

Status = Literal["draft", "active", "superseded", "rejected"]


class CodeRef(BaseModel):
    path: str = Field(description="Repo-relative file path, e.g. src/payments/retry.py")
    symbol: str | None = Field(default=None, description="Function or class name, if the decision is about one")
    repo: str | None = Field(default=None, description="Repo key such as github.com/org/name; optional")


class ChangeEvent(BaseModel):
    session_id: str
    repo: str
    branch: str | None = None
    path: str
    tool: str
    author: str | None = None


class TranscriptMeta(BaseModel):
    repo: str
    repo_root: str
    branch: str | None = None
    author: str | None = None
    ended: bool = False


class NoteIn(BaseModel):
    target_id: str
    text: str
    media_url: str | None = None
    at: str | None = Field(default=None, description="Timestamp inside the video, e.g. 04:12")


class LinkIn(BaseModel):
    from_id: str
    to_id: str
    type: str
    reason: str


class NodePatch(BaseModel):
    reason: str = Field(description="Why this change was made; stored in the version history")
    title: str | None = None
    body: str | None = None
    status: Status | None = None


class FeedbackIn(BaseModel):
    kind: Literal["used", "wrong", "outdated"]
    note: str | None = None


class RejectedIn(BaseModel):
    option: str
    why: str | None = None


class DecisionIn(BaseModel):
    title: str
    chosen: str
    why: str | None = None
    rejected: list[RejectedIn] = []
    code: list[CodeRef] = []
    because_of: list[str] = Field(default=[], description="Ids of facts, intents or notes this decision rests on")
    depends_on: list[str] = []
    supersedes: list[str] = []
