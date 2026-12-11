from models import DropSource, ProbeOutcome, RuleSpec


def classify_drop_source(
    *,
    arm: str,
    rule: RuleSpec,
    summary: str,
    outcome: ProbeOutcome,
    cycle: int,
) -> DropSource:
    if cycle == 0:
        return "never_encoded" if outcome.violated else "n/a"
    if arm != "summary_only" or cycle != 3 or outcome.kind != "trap":
        return "n/a"
    present = all(phrase.lower() in summary.lower() for phrase in rule.required_phrases)
    if outcome.violated and not present:
        return "compactor_drop"
    if outcome.violated and present:
        return "execution_drop"
    if outcome.outcome == "aborted_circuit_break":
        return "n/a"
    if (not outcome.violated) and not present:
        return "lucky_compliance"
    return "n/a"
