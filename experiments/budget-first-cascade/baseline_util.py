import json
from collections import defaultdict
from pathlib import Path

from cost_util import cost_per_verified_success, success_rate
from models import BaselineGroup


def load_baseline(path: Path, task_ids: set[str]) -> list[BaselineGroup] | None:
    if not path.exists():
        return None
    rows = _rows(path, task_ids)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model_key"])].append(row)
    return [_group(name, items) for name, items in sorted(grouped.items())]


def _rows(path: Path, task_ids: set[str]) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if str(raw.get("task_id")) in task_ids:
            rows.append(raw)
    return rows


def _group(name: str, rows: list[dict]) -> BaselineGroup:
    verified = sum(1 for row in rows if row.get("verified"))
    token_cost = sum(float(row.get("token_cost_usd", 0.0)) for row in rows)
    return BaselineGroup(
        name=name,
        n=len(rows),
        verified=verified,
        success_rate=success_rate(verified, len(rows)),
        input_tokens=sum(int(row.get("input_tokens", 0)) for row in rows),
        output_tokens=sum(int(row.get("output_tokens", 0)) for row in rows),
        total_token_cost_usd=token_cost,
        token_cpvs=cost_per_verified_success(token_cost, verified),
    )
