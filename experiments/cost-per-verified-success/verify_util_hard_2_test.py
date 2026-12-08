from pathlib import Path

import yaml

from tasks_util import load_tasks
from verify_util import golden_output, verify_output

HARD_2_TASKS_PATH = Path(__file__).resolve().parent / "tasks" / "task_set_hard_2.yaml"


def _task(task_id: str):
    tasks = {task.id: task for task in load_tasks(HARD_2_TASKS_PATH)}
    return tasks[task_id]


def test_invoice_due_after_stacked_adjustments_golden():
    task = _task("invoice_due_after_stacked_adjustments")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "446.04") is False


def test_classify_ticket_ordered_policy_golden():
    task = _task("classify_ticket_ordered_policy")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "P0") is False


def test_sla_due_date_after_close_golden():
    task = _task("sla_due_date_after_close")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "2024-03-13") is False


def test_extract_latest_open_orders_golden():
    task = _task("extract_latest_open_orders")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, '["ORD-2200"]') is False


def test_dedupe_emails_gmail_dots_golden():
    task = _task("dedupe_emails_gmail_dots")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, '["janedoe@gmail.com"]') is False


def test_json_address_comma_in_name_golden():
    task = _task("json_address_comma_in_name")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, '{"name": "Jane Doe", "street": "100 Main St."}') is False


def test_business_days_between_golden():
    task = _task("business_days_between")
    assert verify_output(task, golden_output(task)) is True


def test_largest_remainder_allocate_golden():
    task = _task("largest_remainder_allocate")
    assert verify_output(task, golden_output(task)) is True


def test_iso_date_edt_summer_golden():
    task = _task("iso_date_edt_summer")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "2024-07-15T16:30:00-05:00") is False


def test_merge_half_open_intervals_golden():
    task = _task("merge_half_open_intervals")
    assert verify_output(task, golden_output(task)) is True


def test_hard_2_yaml_has_ten_unique_ids():
    raw = yaml.safe_load(HARD_2_TASKS_PATH.read_text(encoding="utf-8"))
    ids = [item["id"] for item in raw["tasks"]]
    assert len(ids) == 10
    assert len(ids) == len(set(ids))