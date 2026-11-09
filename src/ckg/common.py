"""Helpers shared by the server and the Claude Code hook.

Standard library only: the hook imports this file with whatever python3 is on
the developer's machine, before any project dependencies are installed.
"""

from __future__ import annotations

import json
import re
import secrets
import subprocess
from datetime import UTC, datetime, timedelta

# Order matters: more specific patterns run first so a generic one doesn't
# half-match a key that a specific one would have caught.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    # These two keep the label (group 1) and redact only the value.
    ("bearer", re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._\-]{20,}")),
    (
        "assignment",
        re.compile(
            r"(?i)((?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)"
            r"[\"']?\s*[:=]\s*[\"']?)[^\s\"',;]{8,}"
        ),
    ),
]


def scrub(text: str) -> str:
    """Replace anything that looks like a credential with [REDACTED:<kind>]."""
    for kind, pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m, k=kind: f"{m.group(1)}[REDACTED:{k}]", text)
        else:
            text = pattern.sub(f"[REDACTED:{kind}]", text)
    return text


def _scrub_value(value):
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list):
        return [_scrub_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub_value(v) for k, v in value.items()}
    return value


def scrub_jsonl(text: str) -> str:
    """Scrub every string inside a JSONL document, keeping each line valid JSON.

    Scrubbing the raw text would break JSON escapes (a redaction can swallow
    the backslash in front of a quote), so each line is parsed first.
    """
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.dumps(_scrub_value(json.loads(line)), ensure_ascii=False))
        except json.JSONDecodeError:
            out.append(scrub(line))
    return "\n".join(out) + ("\n" if out else "")


def normalize_remote(url: str) -> str:
    """Turn any git remote URL into a stable repo key, e.g. 'github.com/org/repo'.

    Developers clone the same repo over https or ssh into different folders,
    so the remote, not the local path, identifies the repo across the team.
    """
    u = url.strip()
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u)  # https://, ssh://
    u = re.sub(r"^[^@/]+@", "", u)  # git@, user:token@
    if re.match(r"^[^/]+:[^/0-9]", u):  # scp style: github.com:org/repo
        u = u.replace(":", "/", 1)
    u = re.sub(r"\.git$", "", u).rstrip("/")
    return u.lower()


def git_author_name(cwd: str | None = None) -> str | None:
    """The name git puts on commits: user.name, or git's own fallback when it's unset
    (the OS account's full name). Using it keeps names in the graph the same as in
    `git log` and `git blame`."""
    try:
        out = subprocess.run(["git", "var", "GIT_AUTHOR_IDENT"], cwd=cwd, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    name = out.stdout.split(" <")[0].strip() if out.returncode == 0 else ""
    return name or None


ID_PREFIX = {
    "Intent": "int",
    "Fact": "fact",
    "Decision": "dec",
    "Option": "opt",
    "Note": "note",
    "Media": "media",
    "Change": "chg",
    "Version": "ver",
}


def new_id(kind: str) -> str:
    return f"{ID_PREFIX.get(kind, kind.lower())}_{secrets.token_hex(4)}"


def now_iso() -> str:
    # One fixed format everywhere, so ISO strings compare correctly as text in Cypher.
    return datetime.now(UTC).isoformat(timespec="seconds")


def now_precise() -> str:
    # For ordering events that can happen within one second (an edit vs. a save).
    # Still sorts correctly as text against now_iso() values.
    return datetime.now(UTC).isoformat(timespec="microseconds")


def iso_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
