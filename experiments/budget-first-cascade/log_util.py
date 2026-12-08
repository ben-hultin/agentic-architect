import json
from dataclasses import asdict
from pathlib import Path

from models import AttemptRecord, RunRecord


def attempt_from_dict(raw: dict) -> AttemptRecord:
    return AttemptRecord(
        tier_key=raw["tier_key"],
        model_id=raw["model_id"],
        kind=raw["kind"],
        input_tokens=int(raw["input_tokens"]),
        output_tokens=int(raw["output_tokens"]),
        token_cost_usd=float(raw["token_cost_usd"]),
        outcome=raw.get("outcome"),
        error=raw.get("error"),
        output_excerpt=raw.get("output_excerpt", ""),
    )


def record_from_dict(raw: dict) -> RunRecord:
    attempts = tuple(attempt_from_dict(item) for item in raw.get("attempts", []))
    return RunRecord(
        run_id=raw["run_id"],
        task_id=raw["task_id"],
        trial_index=int(raw["trial_index"]),
        retries=int(raw["retries"]),
        input_tokens=int(raw["input_tokens"]),
        output_tokens=int(raw["output_tokens"]),
        token_cost_usd=float(raw["token_cost_usd"]),
        verified=bool(raw["verified"]),
        passing_model=raw.get("passing_model"),
        outcome=raw["outcome"],
        caught_silent=bool(raw.get("caught_silent", False)),
        latency_ms=int(raw["latency_ms"]),
        error=raw.get("error"),
        output_excerpt=raw.get("output_excerpt", ""),
        timestamp=raw["timestamp"],
        attempts=attempts,
        schema_version=int(raw.get("schema_version", 1)),
    )


def read_jsonl(path: Path) -> list[RunRecord]:
    if not path.exists():
        return []
    records: list[RunRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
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
