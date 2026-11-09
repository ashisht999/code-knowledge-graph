"""Read a Claude Code session transcript (JSONL) into the parts that matter.

Claude Code writes one JSON object per line: user prompts, Claude's replies,
tool calls and tool results, each with a uuid, timestamp, gitBranch and cwd.
We keep what explains *why* code changed: what the user asked and corrected,
what Claude said, which files it edited, and which commands failed. File reads
and searches are dropped as noise.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
_STRIP_TAGS = re.compile(
    r"<(system-reminder|ide_selection|ide_opened_file|ide_diagnostics)>.*?</\1>", re.S
)


@dataclass
class Msg:
    uuid: str
    role: str  # user | assistant | edit | command | tool_error | interrupt
    text: str
    ts: str = ""
    path: str | None = None


@dataclass
class ParsedSession:
    session_id: str = ""
    title: str | None = None
    branch: str | None = None
    cwd: str | None = None
    messages: list[Msg] = field(default_factory=list)

    @property
    def edits(self) -> list[Msg]:
        return [m for m in self.messages if m.role == "edit"]


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _clean(text: str) -> str:
    return _STRIP_TAGS.sub("", text).strip()


def _edit_summary(name: str, inp: dict) -> str:
    if name == "Write":
        return f"wrote file ({len((inp.get('content') or '').splitlines())} lines)"
    if name == "Edit":
        old = len((inp.get("old_string") or "").splitlines())
        new = len((inp.get("new_string") or "").splitlines())
        return f"edited (-{old}/+{new} lines)"
    if name == "MultiEdit":
        return f"made {len(inp.get('edits') or [])} edits"
    return "edited notebook"


def parse_transcript(lines) -> ParsedSession:
    s = ParsedSession()
    tool_names: dict[str, str] = {}  # tool_use id -> short description, to label failures
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            continue
        t = d.get("type")
        if t == "ai-title" and d.get("aiTitle"):
            s.title = d["aiTitle"]
            continue
        if t not in ("user", "assistant"):
            continue
        s.session_id = d.get("sessionId") or s.session_id
        s.branch = d.get("gitBranch") or s.branch
        s.cwd = d.get("cwd") or s.cwd
        uuid, ts = d.get("uuid", ""), d.get("timestamp", "")
        content = (d.get("message") or {}).get("content")

        if t == "user":
            if d.get("isMeta"):  # skill bodies and other injected text, not the user
                continue
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error"):
                        out = b.get("content")
                        out = out if isinstance(out, str) else _text_of(out)
                        label = tool_names.get(b.get("tool_use_id", ""), "tool")
                        s.messages.append(Msg(uuid, "tool_error", f"{label} failed: {out[:400]}", ts))
            text = _clean(_text_of(content))
            if not text:
                continue
            if text.startswith("[Request interrupted"):
                s.messages.append(Msg(uuid, "interrupt", "(user interrupted Claude)", ts))
            else:
                s.messages.append(Msg(uuid, "user", text, ts))
            continue

        for b in content or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and b.get("text", "").strip():
                s.messages.append(Msg(uuid, "assistant", b["text"].strip(), ts))
            elif b.get("type") == "tool_use":
                name, inp = b.get("name", ""), b.get("input") or {}
                if name in EDIT_TOOLS:
                    path = inp.get("file_path") or inp.get("notebook_path")
                    tool_names[b.get("id", "")] = f"{name} {path}"
                    s.messages.append(Msg(uuid, "edit", _edit_summary(name, inp), ts, path=path))
                elif name == "Bash":
                    cmd = (inp.get("command") or "").strip().splitlines()
                    short = (cmd[0][:160] + (" ..." if len(cmd) > 1 else "")) if cmd else ""
                    tool_names[b.get("id", "")] = f"command `{short}`"
                    s.messages.append(Msg(uuid, "command", short, ts))
    return s


def repo_relative(path: str | None, repo_root: str | None) -> str | None:
    """Path relative to the repo root, or None if the file is outside the repo."""
    if not path:
        return None
    if not repo_root:
        return path
    root = os.path.normpath(repo_root)
    p = os.path.normpath(path)
    if p == root or not p.startswith(root + os.sep):
        return None
    return os.path.relpath(p, root)


_LABEL = {
    "user": "USER",
    "assistant": "CLAUDE",
    "edit": "EDIT",
    "command": "RAN",
    "tool_error": "FAILED",
    "interrupt": "USER",
}


def render(messages: list[Msg], *, start: int, repo_root: str | None, max_chars: int, per_msg: int = 3000) -> tuple[str, bool]:
    """Render messages[start:] as compact lines tagged [m<index>] for evidence.

    Returns (text, truncated). When over budget the oldest lines are dropped,
    since the latest messages show where the session ended up.
    """
    lines = []
    for i in range(start, len(messages)):
        m = messages[i]
        text = m.text if len(m.text) <= per_msg else m.text[:per_msg] + " [...]"
        if m.role == "edit":
            rel = repo_relative(m.path, repo_root)
            if rel is None:
                continue  # edits outside the repo (e.g. Claude's own memory files)
            text = f"{rel}: {text}"
        lines.append(f"[m{i}] {_LABEL[m.role]}: {text}")
    out, size, truncated = [], 0, False
    for line in reversed(lines):
        size += len(line) + 1
        if size > max_chars:
            truncated = True
            break
        out.append(line)
    return "\n".join(reversed(out)), truncated
