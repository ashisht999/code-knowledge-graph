import json

from ckg.transcript import parse_transcript, render, repo_relative


def _line(**d):
    return json.dumps(d)


def _user(uuid, content, **extra):
    return _line(type="user", uuid=uuid, sessionId="s1", gitBranch="feature/retry", cwd="/repo",
                 timestamp="2026-11-08T10:00:00Z", message={"role": "user", "content": content}, **extra)


def _assistant(uuid, blocks):
    return _line(type="assistant", uuid=uuid, sessionId="s1", gitBranch="feature/retry", cwd="/repo",
                 timestamp="2026-11-08T10:01:00Z", message={"role": "assistant", "content": blocks})


TRANSCRIPT = [
    _user("u1", [{"type": "text", "text": "Add retry to payments <system-reminder>noise</system-reminder>"}]),
    _user("u2", [{"type": "text", "text": "skill body that the user did not write"}], isMeta=True),
    _assistant("a1", [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "I'll add backoff."}]),
    _assistant("a2", [{"type": "tool_use", "id": "t1", "name": "Edit",
                       "input": {"file_path": "/repo/src/retry.py", "old_string": "a", "new_string": "b\nc"}}]),
    _assistant("a3", [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "pytest -q\necho done"}}]),
    _user("u3", [{"type": "tool_result", "tool_use_id": "t2", "is_error": True, "content": "1 failed"}]),
    _assistant("a4", [{"type": "tool_use", "id": "t3", "name": "Read", "input": {"file_path": "/repo/x.py"}}]),
    _assistant("a5", [{"type": "tool_use", "id": "t4", "name": "Write",
                       "input": {"file_path": "/home/me/.claude/memory/x.md", "content": "m"}}]),
    _user("u4", [{"type": "text", "text": "[Request interrupted by user for tool use]"}]),
    _user("u5", "No, don't use a queue, the provider rate-limits us"),
    _line(type="ai-title", aiTitle="Payment retry", sessionId="s1"),
    "not json",
]


def test_parse_keeps_what_explains_why():
    s = parse_transcript(TRANSCRIPT)
    assert s.title == "Payment retry"
    assert s.branch == "feature/retry"
    roles = [m.role for m in s.messages]
    assert roles == ["user", "assistant", "edit", "command", "tool_error", "edit", "interrupt", "user"]
    assert s.messages[0].text == "Add retry to payments"  # system reminder stripped
    assert "skill body" not in " ".join(m.text for m in s.messages)  # meta messages dropped
    assert s.messages[2].path == "/repo/src/retry.py"
    assert s.messages[2].text == "edited (-1/+2 lines)"
    assert s.messages[4].text.startswith("command `pytest -q ...` failed: 1 failed")
    assert [e.path for e in s.edits] == ["/repo/src/retry.py", "/home/me/.claude/memory/x.md"]


def test_render_tags_messages_and_skips_files_outside_repo():
    s = parse_transcript(TRANSCRIPT)
    text, truncated = render(s.messages, start=0, repo_root="/repo", max_chars=10_000)
    assert not truncated
    assert "[m2] EDIT: src/retry.py: edited (-1/+2 lines)" in text
    assert "memory/x.md" not in text
    assert "[m7] USER: No, don't use a queue" in text


def test_render_drops_oldest_lines_when_over_budget():
    s = parse_transcript(TRANSCRIPT)
    text, truncated = render(s.messages, start=0, repo_root="/repo", max_chars=80)
    assert truncated
    assert "[m7]" in text and "[m0]" not in text


def test_render_starts_after_already_distilled_messages():
    s = parse_transcript(TRANSCRIPT)
    text, _ = render(s.messages, start=6, repo_root="/repo", max_chars=10_000)
    assert text.startswith("[m6]")


def test_repo_relative():
    assert repo_relative("/repo/src/a.py", "/repo") == "src/a.py"
    assert repo_relative("/repository/a.py", "/repo") is None
    assert repo_relative("/other/a.py", "/repo") is None
