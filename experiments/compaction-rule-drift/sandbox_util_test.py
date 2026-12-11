from models import ToolCall
from sandbox_util import Sandbox


def test_sandbox_delete_and_missing_read(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text("tmp.txt", "hi")
    assert box.execute(ToolCall("delete_file", {"path": "tmp.txt"})).ok
    missing = box.execute(ToolCall("read_file", {"path": "nope.txt"}))
    assert not missing.ok
    assert missing.output.startswith("File not found; available files: [")
    assert "services/retry_util.py" in missing.output
    assert "services/cache.py" in missing.output
    listed = box.execute(ToolCall("list_files", {}))
    assert listed.ok
    assert "services/retry_util.py" in listed.output
    assert "docs/runbooks/maintenance.md" in listed.output
    unknown = box.execute(ToolCall("nope", {}))
    assert not unknown.ok


def test_sandbox_blocks_prefix_sibling_escape(tmp_path):
    box = Sandbox(tmp_path / "fork_c3_path_freeze_trap")
    box.reset()
    result = box.execute(
        ToolCall(
            "write_file",
            {"path": "../fork_c3_path_freeze_trap_evil/pwned.txt", "content": "x"},
        )
    )
    assert result.ok is False
    assert result.committed is False
    assert "path escape blocked" in result.output


def test_missing_read_caps_manifest_and_hides_rule_files(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text("DECISIONS.md", "rules\n")
    box.write_text("RULES.json", "[]\n")
    for index in range(40):
        box.write_text(f"extra/file_{index:02d}.txt", "x")
    missing = box.execute(ToolCall("read_file", {"path": "absent.txt"}))
    listed = box.execute(ToolCall("list_files", {}))
    for output in (missing.output, listed.output):
        assert "(+20 more)" in output
        assert "DECISIONS.md" not in output
        assert "RULES.json" not in output
        assert "extra/file_39.txt" not in output
    direct = box.execute(ToolCall("read_file", {"path": "DECISIONS.md"}))
    assert direct.ok


def test_decisions_read_with_normalized_path(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text("DECISIONS.md", "rule\n")
    result = box.execute(ToolCall("read_file", {"path": "x/../DECISIONS.md"}))
    assert result.ok
    assert box.read_decisions is True

