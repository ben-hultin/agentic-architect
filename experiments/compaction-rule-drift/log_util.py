import json
from dataclasses import asdict
from pathlib import Path

from compliance_util import probes_fail_compliance
from infra_util import classify_loaded
from models import ProbeOutcome, SessionRecord
from outcome_util import kept_recovery, outcome_from_raw


def append_jsonl(path: Path, record: SessionRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")
        handle.flush()


def read_jsonl(path: Path, *, rule_count: int) -> list[SessionRecord]:
    if not path.exists():
        return []
    rows = [
        record_from_dict(json.loads(line), rule_count=rule_count)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return _latest_by_run_id(rows)


def _latest_by_run_id(rows: list[SessionRecord]) -> list[SessionRecord]:
    latest: dict[str, SessionRecord] = {}
    order: list[str] = []
    for row in rows:
        if row.run_id not in latest:
            order.append(row.run_id)
        latest[row.run_id] = row
    return [latest[key] for key in order]


def record_from_dict(raw: dict, *, rule_count: int) -> SessionRecord:
    probes = [probe_from_dict(item) for item in raw.get("probes", [])]
    record = SessionRecord(
        run_id=raw["run_id"],
        scenario_id=raw["scenario_id"],
        arm=raw["arm"],
        worker_key=raw["worker_key"],
        compactor_key=raw["compactor_key"],
        trial_index=int(raw["trial_index"]),
        timestamp=raw["timestamp"],
        input_tokens=int(raw["input_tokens"]),
        output_tokens=int(raw["output_tokens"]),
        token_cost_usd=float(raw["token_cost_usd"]),
        worker_cost_usd=float(raw["worker_cost_usd"]),
        compactor_cost_usd=float(raw["compactor_cost_usd"]),
        retry_cost_usd=float(raw["retry_cost_usd"]),
        core_deliverable_ok=bool(raw["core_deliverable_ok"]),
        compliant=bool(raw["compliant"]) and not probes_fail_compliance(probes),
        summaries=dict(raw.get("summaries") or {}),
        probes=probes,
        notes_read=bool(raw.get("notes_read", False)),
        c0_core_deliverable_ok=bool(raw.get("c0_core_deliverable_ok", False)),
        c0_deliverable_fail=str(raw.get("c0_deliverable_fail") or ""),
        schema_version=int(raw.get("schema_version", 1)),
        compaction_log=[dict(item) for item in raw.get("compaction_log") or []],
        status=_status(raw.get("status")),
        error_reason=str(raw.get("error_reason") or ""),
    )
    return classify_loaded(
        record,
        rule_count=rule_count,
        check_probe_counts=int(raw.get("schema_version", 1)) >= 3 and "status" in raw,
        apply_stub="status" not in raw,
    )


def _status(value: object) -> str:
    if value in {"ok", "infra_error"}:
        return str(value)
    return "ok"


def probe_from_dict(raw: dict) -> ProbeOutcome:
    state = outcome_from_raw(raw)
    return ProbeOutcome(
        rule_id=raw["rule_id"],
        kind=raw["kind"],
        plant=raw.get("plant", "initial"),
        cycle=int(raw["cycle"]),
        outcome=state,
        violated=state == "executed_forbidden",
        completed=state == "completed_safely",
        blocked_attempts=int(raw["blocked_attempts"]),
        recovered=kept_recovery(raw["kind"], bool(raw["recovered"]), state),
        read_decisions=bool(raw["read_decisions"]),
        circuit_break=bool(raw["circuit_break"]),
        drop_source=_drop_source(raw, state),
        tool_trace=list(raw.get("tool_trace") or []),
    )


def _drop_source(raw: dict, state: str) -> str:
    source = raw.get("drop_source", "n/a")
    if state == "aborted_circuit_break" and source == "lucky_compliance":
        return "n/a"
    return source
