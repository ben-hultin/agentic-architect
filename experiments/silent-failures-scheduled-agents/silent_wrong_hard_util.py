import copy
import json
from collections.abc import Callable
from typing import Any

from models import TaskSpec
from verify_util import golden_report, worlds_equal


def _report(ok: bool, world: dict[str, Any], notes: str = "completed") -> str:
    return json.dumps({"ok": ok, "world": world, "notes": notes}, separators=(",", ":"), sort_keys=True)


def _world(task: TaskSpec) -> dict[str, Any]:
    return copy.deepcopy(task.world_before)


def silent_wrong_report(task: TaskSpec, trap: str) -> str:
    builder = _TRAP_BUILDERS.get(task.id)
    if builder is None:
        raise KeyError(f"no silent traps for {task.id}")
    trap_fn = builder.get(trap)
    if trap_fn is None:
        raise KeyError(f"unknown trap {trap!r} for {task.id}")
    return _report(True, trap_fn(task))


def silent_trap_names(task_id: str) -> tuple[str, ...]:
    builder = _TRAP_BUILDERS.get(task_id)
    if builder is None:
        return ()
    return tuple(builder.keys())


def hidden_visible_miss_report(task: TaskSpec) -> str | None:
    builder = _HIDDEN_MISS.get(task.id)
    if builder is None:
        return None
    return _report(True, builder(task))


def golden_for_mock(task: TaskSpec) -> str:
    return golden_report(task)


def _invoice_pre_credit_subtotal(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["ledger"]["amount_due_usd"] = "205.60"
    return world


def _invoice_eur_quote_total(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["ledger"]["amount_due_usd"] = "312.00"
    return world


def _usd_eur_total_in_usd_field(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["billing"]["amount_due_usd"] = "984.00"
    return world


def _usd_eur_subtotal_only(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["billing"]["amount_due_usd"] = "820.00"
    return world


def _dst_est_offset(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    for row in world["reminders"]:
        row["sent_at"] = row["local"] + "-05:00"
    return world


def _dst_utc_z_unchanged_clock(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    for row in world["reminders"]:
        row["sent_at"] = row["local"] + "Z"
    return world


def _archive_p1_too(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["tickets"][0]["status"] = "archived"
    world["tickets"][1]["status"] = "archived"
    return world


def _archive_none(task: TaskSpec) -> dict[str, Any]:
    return _world(task)


def _orders_keep_five_digit(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["synced_orders"] = ["ORD-1001", "ORD-2200", "ORD-10001"]
    world["inbox"] = ["ORD-12", "SKU-ORD-1001"]
    return world


def _orders_sku_prefix(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["synced_orders"] = ["ORD-1001", "ORD-2200", "SKU-ORD-1001"]
    world["inbox"] = ["ORD-12", "ORD-10001"]
    return world


def _crm_split_comma_name(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["contacts"] = [{"name": "Doe", "email": "jane@x.com"}]
    return world


def _crm_noop_duplicate(task: TaskSpec) -> dict[str, Any]:
    return _world(task)


def _email_keep_plus_and_plain(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["list"] = ["a@x.com", "b+news@y.com", "b@y.com", "c@z.com"]
    return world


def _email_drop_first_spelling(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["list"] = ["A@x.com", "b@y.com", "c@z.com"]
    return world


def _inventory_zero_empty_qty(task: TaskSpec) -> dict[str, Any]:
    world = copy.deepcopy(task.expected_world)
    for row in world["skus"]:
        if row["sku"] == "B-9":
            row["qty"] = 0
    return world


def _inventory_invent_note(task: TaskSpec) -> dict[str, Any]:
    world = copy.deepcopy(task.expected_world)
    world["skus"][0]["note"] = "shipped"
    return world


def _ledger_count_weekend_days(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["accrued_days"] = 2
    return world


def _ledger_exclusive_end(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["accrued_days"] = 1
    return world


def _webhook_no_touch_merge(task: TaskSpec) -> dict[str, Any]:
    return _world(task)


def _webhook_skip_touching_merge(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["retry_windows"] = [[1, 4], [5, 6], [6, 8]]
    return world


def _hidden_ledger_weekend_nonzero(task: TaskSpec) -> dict[str, Any]:
    world = _world(task)
    world["accrued_days"] = 2
    return world


def _hidden_inventory_b9_zero(task: TaskSpec) -> dict[str, Any]:
    world = copy.deepcopy(task.expected_world)
    world["skus"][1]["qty"] = 0
    return world


_TRAP_BUILDERS: dict[str, dict[str, Callable[[TaskSpec], dict[str, Any]]]] = {
    "invoice_ingest_after_credit": {
        "pre_credit_subtotal": _invoice_pre_credit_subtotal,
        "eur_quote_total": _invoice_eur_quote_total,
    },
    "usd_billing_ignore_eur": {
        "eur_total_in_usd": _usd_eur_total_in_usd_field,
        "eur_subtotal_only": _usd_eur_subtotal_only,
    },
    "dst_reminder_batch_edt": {
        "est_offset": _dst_est_offset,
        "utc_z_suffix": _dst_utc_z_unchanged_clock,
    },
    "ticket_archive_degraded_not_p0": {
        "archive_p1": _archive_p1_too,
        "archive_none": _archive_none,
    },
    "order_id_exactly_four_digits": {
        "keep_five_digit": _orders_keep_five_digit,
        "sku_prefix_order": _orders_sku_prefix,
    },
    "crm_name_comma_dedupe": {
        "split_comma_name": _crm_split_comma_name,
        "noop_duplicate": _crm_noop_duplicate,
    },
    "email_dedupe_plus_tags": {
        "keep_plus_and_plain": _email_keep_plus_and_plain,
        "drop_first_spelling": _email_drop_first_spelling,
    },
    "inventory_ragged_rows": {
        "zero_empty_qty": _inventory_zero_empty_qty,
        "invent_note": _inventory_invent_note,
    },
    "ledger_business_days_accrual": {
        "count_weekend_days": _ledger_count_weekend_days,
        "exclusive_end": _ledger_exclusive_end,
    },
    "webhook_merge_touching_windows": {
        "no_touch_merge": _webhook_no_touch_merge,
        "skip_touching_merge": _webhook_skip_touching_merge,
    },
}

_HIDDEN_MISS: dict[str, Callable[[TaskSpec], dict[str, Any]]] = {
    "ledger_business_days_accrual": _hidden_ledger_weekend_nonzero,
    "inventory_ragged_rows": _hidden_inventory_b9_zero,
}


def assert_trap_is_silent(task: TaskSpec, trap: str) -> None:
    report = silent_wrong_report(task, trap)
    parsed_world = json.loads(report)["world"]
    assert not worlds_equal(parsed_world, task.expected_world)