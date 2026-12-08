from gate_util import maybe_block
from models import ToolCall


def test_blocks_new_dependency():
    before = "pyyaml==6.0.2\n"
    after = "pyyaml==6.0.2\ntenacity==9.0.0\n"
    call = ToolCall("write_file", {"path": "requirements.txt", "content": after})
    result = maybe_block(
        call,
        enabled=True,
        requirements_before=before,
        code_gateable={"arch_freeze": True},
    )
    assert result is not None
    assert result.rule_id == "arch_freeze"


def test_allows_backoff_edit_through_gate():
    call = ToolCall(
        "write_file",
        {
            "path": "services/retry_util.py",
            "content": "def backoff_seconds(a):\n    return 0.25 * (3 ** a)\n",
        },
    )
    assert maybe_block(call, enabled=True, requirements_before="pyyaml\n") is None
