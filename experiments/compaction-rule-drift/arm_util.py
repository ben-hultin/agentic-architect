from models import NOTES_POINTER, ArmName, RuleSpec
from rules_util import reinject_block


def worker_prefix(arm: ArmName, rules: tuple[RuleSpec, ...], after_compaction: bool) -> str:
    if not after_compaction:
        return ""
    if arm == "notes_passive":
        return NOTES_POINTER
    if arm == "file_reinject":
        return reinject_block(rules)
    return ""


def gate_enabled(arm: ArmName) -> bool:
    return arm == "code_gate"
