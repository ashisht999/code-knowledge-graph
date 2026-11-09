#!/usr/bin/env python3
"""Claude Code hook for the code knowledge graph.

One script handles every hook event (it reads hook_event_name from stdin):
  SessionStart  shows Claude the history of this branch and of changed files
  PostToolUse   records which file was edited; on the first edit of a file in a
                session, shows Claude the decisions recorded on that file
  Stop          if the session edited files since its last save, keeps Claude
                going once to save what it learned via the save_session_knowledge
                MCP tool (Claude Code's own model, no separate API key); otherwise
                uploads the transcript, at most once every 10 minutes
  SessionEnd    uploads the transcript one last time

It never holds Claude up: network calls have short timeouts, uploads run in a
background process, and every failure is ignored. Secrets are scrubbed here,
before the transcript leaves the machine.

Print the settings.json block to install it:  python3 ckg_hook.py --print-config
Environment: CKG_URL (default http://localhost:8765), CKG_TOKEN,
CKG_CAPTURE=0 to turn off the save-before-finishing step. Work is credited to the
name git puts on commits (`git var GIT_AUTHOR_IDENT`).
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ckg.common import git_author_name, normalize_remote, scrub_jsonl  # noqa: E402  (stdlib-only module)

URL = os.environ.get("CKG_URL", "http://localhost:8765").rstrip("/")
TOKEN = os.environ.get("CKG_TOKEN", "")
UPLOAD_EVERY_S = float(os.environ.get("CKG_UPLOAD_EVERY", "600"))
CAPTURE = os.environ.get("CKG_CAPTURE", "1") == "1"
STATE_DIR = Path(os.environ.get("CKG_STATE_DIR", Path.home() / ".cache" / "ckg"))
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


def git(cwd: str, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def repo_info(cwd: str) -> dict:
    root = git(cwd, "rev-parse", "--show-toplevel") or cwd
    remote = git(root, "remote", "get-url", "origin")
    return {
        "root": root,
        # The remote identifies the repo across the team; folder paths differ per machine.
        "repo": normalize_remote(remote) if remote else "local/" + Path(root).name.lower().replace(" ", "-"),
        "branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        # Who did the work: the name git puts on this repo's commits.
        "author": git_author_name(root) or os.environ.get("USER"),
    }


def relative(path: str | None, root: str) -> str | None:
    if not path:
        return None
    p, r = os.path.normpath(path), os.path.normpath(root)
    return os.path.relpath(p, r) if p.startswith(r + os.sep) else None


def call(method: str, path: str, payload=None, *, timeout: float, author: str | None = None, gz: bool = False):
    headers = {"Content-Type": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        if gz:
            data = gzip.compress(data)
            headers["Content-Encoding"] = "gzip"
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    if author:
        headers["X-CKG-User"] = author
    req = urllib.request.Request(URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"null")
    except Exception:
        return None


def emit(event: str, text: str | None) -> None:
    if text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}))


def in_background(fn) -> None:
    """Run fn in a detached child so Claude Code doesn't wait on the upload."""
    if not hasattr(os, "fork"):
        fn()
        return
    if os.fork() != 0:
        return
    try:
        os.setsid()
        devnull = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(devnull, fd)
        fn()
    finally:
        os._exit(0)


def changed_files(root: str) -> list[str]:
    """Modified, staged and new files. Unlike `git diff HEAD`, this also works before the first commit."""
    files = []
    for line in (git(root, "status", "--porcelain", "-uall") or "").splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')  # renames: "old -> new"
        if path:
            files.append(path)
    return files


def on_session_start(evt: dict, info: dict) -> None:
    query = urllib.parse.urlencode(
        {"repo": info["repo"], "branch": info["branch"] or "", "files": ",".join(changed_files(info["root"])[:30])}
    )
    res = call("GET", f"/api/context/session-start?{query}", timeout=1.5, author=info["author"])
    emit("SessionStart", res and res.get("context"))


def on_post_tool_use(evt: dict, info: dict) -> None:
    if evt.get("tool_name") not in EDIT_TOOLS:
        return
    inp = evt.get("tool_input") or {}
    rel = relative(inp.get("file_path") or inp.get("notebook_path"), info["root"])
    if not rel:
        return
    payload = {"session_id": evt.get("session_id"), "repo": info["repo"], "branch": info["branch"],
               "path": rel, "tool": evt["tool_name"], "author": info["author"]}
    res = call("POST", "/api/events/change", payload, timeout=0.8, author=info["author"])
    emit("PostToolUse", res and res.get("context"))


def on_stop(evt: dict, info: dict) -> None:
    # stop_hook_active means Claude is already continuing because of this hook:
    # never ask twice in a row, or Claude could loop.
    sid = evt.get("session_id")
    if CAPTURE and sid and not evt.get("stop_hook_active"):
        res = call("POST", f"/api/sessions/{urllib.parse.quote(sid)}/capture-check", {}, timeout=2,
                   author=info["author"])
        if res and res.get("needed"):
            print(json.dumps({"decision": "block", "reason": res["instructions"]}))
            return  # upload on the next stop, once Claude has saved
    upload(evt, info, ended=False)


def upload(evt: dict, info: dict, *, ended: bool) -> None:
    sid, tp = evt.get("session_id"), evt.get("transcript_path")
    if not sid or not tp or not Path(tp).is_file():
        return
    marker = STATE_DIR / f"{sid}.uploaded"
    if not ended and marker.exists() and time.time() - marker.stat().st_mtime < UPLOAD_EVERY_S:
        return

    def send():
        text = scrub_jsonl(Path(tp).read_text(encoding="utf-8", errors="replace"))
        meta = {"repo": info["repo"], "repo_root": info["root"], "branch": info["branch"],
                "author": info["author"], "ended": ended}
        res = call("POST", f"/api/sessions/{sid}/transcript", {"meta": meta, "transcript": text},
                   timeout=20, author=info["author"], gz=True)
        if res is not None:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            marker.touch()

    in_background(send)


def print_config() -> None:
    hook = [{"type": "command", "command": f'python3 "{Path(__file__).resolve()}"', "timeout": 10}]
    config = {
        "hooks": {
            "SessionStart": [{"hooks": hook}],
            "PostToolUse": [{"matcher": "Edit|Write|MultiEdit|NotebookEdit", "hooks": hook}],
            "Stop": [{"hooks": hook}],
            "SessionEnd": [{"hooks": hook}],
        }
    }
    print(json.dumps(config, indent=2))


def main() -> None:
    if "--print-config" in sys.argv:
        print_config()
        return
    try:
        evt = json.load(sys.stdin)
        info = repo_info(evt.get("cwd") or os.getcwd())
        event = evt.get("hook_event_name")
        if event == "SessionStart":
            on_session_start(evt, info)
        elif event == "PostToolUse":
            on_post_tool_use(evt, info)
        elif event == "Stop":
            on_stop(evt, info)
        elif event == "SessionEnd":
            upload(evt, info, ended=True)
    except Exception:
        pass  # a broken hook must never break the developer's session


if __name__ == "__main__":
    main()
