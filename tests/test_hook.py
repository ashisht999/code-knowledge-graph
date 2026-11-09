import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parent.parent / "hooks" / "ckg_hook.py"
spec = importlib.util.spec_from_file_location("ckg_hook", HOOK)
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)


def test_print_config_is_valid_settings_json():
    out = subprocess.run([sys.executable, str(HOOK), "--print-config"], capture_output=True, text=True, check=True)
    cfg = json.loads(out.stdout)
    assert set(cfg["hooks"]) == {"SessionStart", "PostToolUse", "Stop", "SessionEnd"}
    assert str(HOOK) in cfg["hooks"]["Stop"][0]["hooks"][0]["command"]


def test_relative_path_inside_repo_only():
    assert hook.relative("/r/src/a.py", "/r") == "src/a.py"
    assert hook.relative("/rx/a.py", "/r") is None
    assert hook.relative(None, "/r") is None


def test_repo_info_uses_remote_as_repo_key(tmp_path):
    subprocess.run(["git", "init", "-q", "-b", "feature/x"], cwd=tmp_path, check=True)
    subprocess.run(["git", "remote", "add", "origin", "git@github.com:Acme/Pay.git"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Dev From Git"], cwd=tmp_path, check=True)
    info = hook.repo_info(str(tmp_path))
    assert info["repo"] == "github.com/acme/pay"
    assert Path(info["root"]).resolve() == tmp_path.resolve()
    assert info["author"] == "Dev From Git"  # credited to git config user.name


def test_changed_files_works_before_first_commit(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x")
    (tmp_path / "b c.py").write_text("y")
    assert sorted(hook.changed_files(str(tmp_path))) == ["b c.py", "src/a.py"]


def test_bad_input_never_fails():
    r = subprocess.run([sys.executable, str(HOOK)], input="not json", capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == ""


@pytest.fixture
def fake_server():
    """A tiny server that answers capture-check with 'needed' and records the paths it was asked."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps({"needed": True, "instructions": "save please"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", calls
    server.shutdown()


def _run_stop(url, tmp_path, **extra):
    evt = {"hook_event_name": "Stop", "session_id": "s1", "cwd": str(tmp_path), **extra}
    env = {"CKG_URL": url, "PATH": "/usr/bin:/bin", "CKG_STATE_DIR": str(tmp_path / "state")}
    return subprocess.run([sys.executable, str(HOOK)], input=json.dumps(evt), capture_output=True, text=True,
                          env=env, timeout=10)


def test_stop_asks_claude_to_save_when_server_says_so(fake_server, tmp_path):
    url, calls = fake_server
    r = _run_stop(url, tmp_path)
    assert json.loads(r.stdout) == {"decision": "block", "reason": "save please"}
    assert calls == ["/api/sessions/s1/capture-check"]


def test_stop_never_asks_twice_in_a_row(fake_server, tmp_path):
    url, calls = fake_server
    r = _run_stop(url, tmp_path, stop_hook_active=True)
    assert r.stdout == "" and calls == []


def test_server_down_is_silent(tmp_path):
    evt = {"hook_event_name": "PostToolUse", "session_id": "s", "cwd": str(tmp_path), "tool_name": "Edit",
           "tool_input": {"file_path": str(tmp_path / "a.py")}}
    r = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(evt), capture_output=True, text=True,
                       env={"CKG_URL": "http://127.0.0.1:9", "PATH": "/usr/bin:/bin"}, timeout=10)
    assert r.returncode == 0 and r.stdout == ""
