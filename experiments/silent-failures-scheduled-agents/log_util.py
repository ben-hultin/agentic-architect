import json
from dataclasses import asdict, replace
from pathlib import Path

from models import JobOutcome, RunRecord


def record_from_dict(raw: dict) -> RunRecord:
    return RunRecord(
        run_id=raw["run_id"],
        task_id=raw["task_id"],
        model_key=raw["model_key"],
        model_id=raw["model_id"],
        trial_index=int(raw["trial_index"]),
        retries=int(raw["retries"]),
        input_tokens=int(raw["input_tokens"]),
        output_tokens=int(raw["output_tokens"]),
        token_cost_usd=float(raw["token_cost_usd"]),
        outcome=str(raw["outcome"]),
        claimed_ok=bool(raw["claimed_ok"]),
        world_ok=bool(raw["world_ok"]),
        detection_hours=float(raw.get("detection_hours", 0.0)),
        latency_ms=int(raw["latency_ms"]),
        error=raw.get("error"),
        output_excerpt=raw.get("output_excerpt", ""),
        timestamp=raw["timestamp"],
        schema_version=int(raw.get("schema_version", 1)),
    )


def read_jsonl(path: Path) -> list[RunRecord]:
    if not path.exists():
        return []
    records: list[RunRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(record_from_dict(json.loads(line)))
    return records


def write_jsonl(path: Path, records: list[RunRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(record), ensure_ascii=True) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def append_jsonl(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")
        handle.flush()


def update_detection_hours(path: Path, run_id: str, hours: float) -> RunRecord:
    records = read_jsonl(path)
    updated: RunRecord | None = None
    next_records: list[RunRecord] = []
    for record in records:
        if record.run_id == run_id:
            updated = replace(record, detection_hours=hours)
            next_records.append(updated)
        else:
            next_records.append(record)
    if updated is None:
        raise KeyError(f"no run with id {run_id}")
    write_jsonl(path, next_records)
    return updated


def find_run(
    records: list[RunRecord],
  *,
    run_id: str | None = None,
    task_id: str | None = None,
    model_key: str | None = None,
    trial_index: int | None = None,
) -> RunRecord:
    for record in records:
        if run_id is not None and record.run_id != run_id:
            continue
        if task_id is not None and record.task_id != task_id:
            continue
        if model_key is not None and record.model_key != model_key:
            continue
        if trial_index is not None and record.trial_index != trial_index:
            continue
        return record
    raise KeyError("no matching run")