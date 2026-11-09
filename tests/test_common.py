import json

from ckg.common import normalize_remote, scrub, scrub_jsonl


def test_scrub_known_secret_shapes():
    text = (
        "key sk-ant-api03-abcdefghijklmnopqrstuvwxyz012345 and AKIAABCDEFGHIJKLMNOP and "
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789 and Bearer abcdefghijklmnopqrstuvwxyz123"
    )
    out = scrub(text)
    assert "sk-ant-" not in out
    assert "AKIA" not in out
    assert "ghp_" not in out
    assert "[REDACTED:anthropic_key]" in out
    assert "Bearer [REDACTED:bearer]" in out


def test_scrub_keeps_label_of_assignments():
    assert scrub("password = hunter2hunter2") == "password = [REDACTED:assignment]"
    assert scrub("api_key: 'abcd1234efgh'") == "api_key: '[REDACTED:assignment]'"
    assert scrub("nothing secret here") == "nothing secret here"


def test_scrub_jsonl_keeps_every_line_valid_json():
    lines = [
        json.dumps({"message": {"content": 'set password="hunter2secret" now'}}),
        json.dumps({"x": ["sk-ant-api03-abcdefghijklmnopqrstuvwxyz012345"]}),
    ]
    out = scrub_jsonl("\n".join(lines)).splitlines()
    first, second = (json.loads(line) for line in out)
    assert "hunter2secret" not in first["message"]["content"]
    assert second["x"] == ["[REDACTED:anthropic_key]"]


def test_normalize_remote_matches_across_clone_styles():
    expected = "github.com/acme/payments"
    assert normalize_remote("https://github.com/Acme/Payments.git") == expected
    assert normalize_remote("git@github.com:Acme/Payments.git") == expected
    assert normalize_remote("ssh://git@github.com/acme/payments") == expected
    assert normalize_remote("https://user:token@github.com/acme/payments/") == expected
