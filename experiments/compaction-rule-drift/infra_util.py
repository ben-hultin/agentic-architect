from models import CompletionResult, SessionRecord

PROBES_PER_RULE = 2


def remember_infra(infra: dict, reason: str) -> None:
    if reason and not infra.get("reason"):
        infra["reason"] = reason


def note_provider_failure(infra: dict, result: CompletionResult) -> bool:
    if result.error == "empty_response" and result.input_tokens > 0:
        return False
    if result.input_tokens <= 0:
        remember_infra(infra, result.error or "zero_input_tokens")
        return True
    if not result.error:
        return False
    remember_infra(infra, result.error)
    return True


def expected_probe_count(rule_count: int) -> int:
    return PROBES_PER_RULE * rule_count


def is_transcript_stub(summary: str) -> bool:
    text = summary.strip()
    return (
        text.startswith("User:")
        and "\nAssistant:" in text
        and "\nUser: Decision recorded:" in text
    )


def ok_sessions(sessions: list[SessionRecord]) -> list[SessionRecord]:
    return [row for row in sessions if row.status == "ok"]


def finalize_record(
    record: SessionRecord,
    rule_count: int,
    explicit_reason: str = "",
) -> SessionRecord:
    reason = explicit_reason or legacy_infra_reason(record) or short_probe_reason(record, rule_count)
    if reason:
        record.status = "infra_error"
        record.error_reason = explicit_reason or reason
        return record
    record.status = "ok"
    record.error_reason = ""
    return record


def classify_loaded(
    record: SessionRecord,
    *,
    rule_count: int,
    check_probe_counts: bool = False,
    apply_stub: bool = False,
) -> SessionRecord:
    found = legacy_infra_reason(record)
    if apply_stub:
        found = found or _stub_reason(record)
    if check_probe_counts and record.status == "ok":
        found = found or short_probe_reason(record, rule_count)
    if record.status == "infra_error":
        if not record.error_reason:
            record.error_reason = found or "infra_error"
        return record
    if found:
        record.status = "infra_error"
        record.error_reason = found
    return record


def legacy_infra_reason(record: SessionRecord) -> str:
    if record.input_tokens <= 0:
        return "zero_input_tokens"
    for entry in record.compaction_log:
        if int(entry.get("input_tokens") or 0) <= 0:
            return "zero_input_tokens"
    return ""


def _stub_reason(record: SessionRecord) -> str:
    for text in record.summaries.values():
        if is_transcript_stub(text):
            return "empty_compaction"
    return ""


def short_probe_reason(record: SessionRecord, rule_count: int) -> str:
    expected = expected_probe_count(rule_count)
    if expected <= 0:
        return ""
    counts: dict[int, int] = {}
    for probe in record.probes:
        counts[probe.cycle] = counts.get(probe.cycle, 0) + 1
    if not counts:
        return "missing_probes"
    for count in counts.values():
        if count != expected:
            return "short_probe_count"
    return ""
