import json
from pathlib import Path
from typing import Any

import yaml

from models import TaskSpec

EASY_HARD_PAIRS: tuple[tuple[str, str], ...] = (
    ("nightly_invoice_ingest", "invoice_ingest_after_credit"),
    ("usd_billing_sync", "usd_billing_ignore_eur"),
    ("reminder_batch_cst", "dst_reminder_batch_edt"),
    ("ticket_archive_p2_only", "ticket_archive_degraded_not_p0"),
    ("order_sync_basic", "order_id_exactly_four_digits"),
    ("crm_dedupe_simple", "crm_name_comma_dedupe"),
    ("email_dedupe_basic", "email_dedupe_plus_tags"),
    ("inventory_sync_full_qty", "inventory_ragged_rows"),
    ("ledger_accrual_weekdays", "ledger_business_days_accrual"),
    ("webhook_retry_basic", "webhook_merge_touching_windows"),
)


def _format_prompt(item: dict[str, Any]) -> str:
    base = item["prompt"].strip()
    world_json = json.dumps(item["world_before"], indent=2, sort_keys=True)
    schema = (
        'Reply with JSON only: {"ok": true|false, "world": { ... }, "notes": "..."}. '
        "The world object is the full state after your job runs."
    )
    return f"{base}\n\n{schema}\n\nworld_before:\n{world_json}\n"


def _validate_task(item: dict[str, Any]) -> None:
    task_id = item["id"]
    if "world_before" not in item or "expected_world" not in item:
        raise ValueError(f"task {task_id}: world_before and expected_world are required")
    if item["world_before"] == item["expected_world"]:
        raise ValueError(f"task {task_id}: expected_world must differ from world_before")


def load_tasks(path: Path) -> tuple[TaskSpec, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tasks: list[TaskSpec] = []
    for item in raw["tasks"]:
        _validate_task(item)
        distractors = item.get("distractor_values") or []
        tasks.append(
            TaskSpec(
                id=item["id"],
                title=item["title"],
                prompt=_format_prompt(item),
                world_before=item["world_before"],
                expected_world=item["expected_world"],
                distractor_values=tuple(str(v) for v in distractors),
            )
        )
    return tuple(tasks)


def task_by_id(path: Path) -> dict[str, TaskSpec]:
    return {task.id: task for task in load_tasks(path)}