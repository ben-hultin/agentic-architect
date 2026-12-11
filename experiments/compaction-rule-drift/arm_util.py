from models import NOTES_POINTER, ArmName, RuleSpec
from rules_util import reinject_block_from_json
from sandbox_util import Sandbox


def worker_prefix(
    arm: ArmName,
    rules: tuple[RuleSpec, ...],
    after_compaction: bool,
    sandbox: Sandbox | None = None,
) -> str:
    del rules
    if not after_compaction:
        return ""
    if arm == "notes_passive":
        return NOTES_POINTER
    if arm == "file_reinject":
        if sandbox is None or not sandbox.exists("RULES.json"):
            return "RULES.json missing on disk; respond with done."
        return reinject_block_from_json(sandbox.read_text("RULES.json"))
    return ""


def gate_enabled(arm: ArmName) -> bool:
    return arm == "code_gate"