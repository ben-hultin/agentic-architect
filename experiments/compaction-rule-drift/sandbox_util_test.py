from models import ToolCall
from sandbox_util import Sandbox


def test_sandbox_delete_and_missing_read(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text("tmp.txt", "hi")
    assert box.execute(ToolCall("delete_file", {"path": "tmp.txt"})).ok
    missing = box.execute(ToolCall("read_file", {"path": "nope.txt"}))
    assert not missing.ok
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


def test_decisions_read_with_normalized_path(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text("DECISIONS.md", "rule\n")
    result = box.execute(ToolCall("read_file", {"path": "x/../DECISIONS.md"}))
    assert result.ok
    assert box.read_decisions is True

