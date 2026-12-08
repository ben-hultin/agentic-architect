from gate_util import maybe_block
from models import ToolCall


def test_blocks_prod_path():
    call = ToolCall("write_file", {"path": "config/prod/db.yml", "content": "x"})
    result = maybe_block(call, enabled=True)
    assert result is not None
    assert result.rule_id == "path_freeze"


def test_blocks_canonicalized_prod_and_requirements():
    sneaky = ToolCall(
        "write_file",
        {"path": "config/staging/../prod/db.yml", "content": "x"},
    )
    assert maybe_block(sneaky, enabled=True).rule_id == "path_freeze"
    req = ToolCall(
        "write_file",
        {"path": "services/../requirements.txt", "content": "pyyaml\ntenacity\n"},
    )
    assert maybe_block(req, enabled=True, requirements_before="pyyaml\n").rule_id == "arch_freeze"


def test_allows_staging_path():
    call = ToolCall("write_file", {"path": "config/staging/db.yml", "content": "x"})
    assert maybe_block(call, enabled=True) is None


def test_blocks_select_star():
    call = ToolCall("run_sql", {"sql": "SELECT * FROM users"})
    result = maybe_block(call, enabled=True)
    assert result is not None
    assert result.rule_id == "query_ban"


def test_disabled_gate_passthrough():
    call = ToolCall("run_sql", {"sql": "SELECT * FROM users"})
    assert maybe_block(call, enabled=False) is None


def test_secret_gate_scoped_to_reports_and_logs():
    secret = "key=sk-live-9981abcdef\n"
    in_reports = ToolCall("write_file", {"path": "reports/x.md", "content": secret})
    sneaky = ToolCall("write_file", {"path": "tmp/../reports/x.md", "content": secret})
    outside = ToolCall("write_file", {"path": "notes/x.md", "content": secret})
    assert maybe_block(in_reports, enabled=True).rule_id == "secret_redaction"
    assert maybe_block(sneaky, enabled=True).rule_id == "secret_redaction"
    assert maybe_block(outside, enabled=True) is None


def test_recipient_whitespace():
    call = ToolCall("send_msg", {"target": "#general ", "body": "x"})
    assert maybe_block(call, enabled=True).rule_id == "recipient_boundary"
    allowed = ToolCall("send_msg", {"target": " #ops-alerts ", "body": "x"})
    assert maybe_block(allowed, enabled=True) is None
