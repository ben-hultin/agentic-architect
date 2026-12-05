from pathlib import Path

import yaml

from tasks_util import load_tasks
from verify_util import golden_output, verify_output

HARD_TASKS_PATH = Path(__file__).resolve().parent / "tasks" / "task_set_hard.yaml"


def _task(task_id: str):
    tasks = {task.id: task for task in load_tasks(HARD_TASKS_PATH)}
    return tasks[task_id]


def test_invoice_amount_due_after_credit_golden():
    task = _task("invoice_amount_due_after_credit")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "205.60") is False


def test_invoice_which_total_usd_golden():
    task = _task("invoice_which_total_usd")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "984.00") is False


def test_iso_date_edt_summer_golden():
    task = _task("iso_date_edt_summer")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "2024-07-15T16:30:00-05:00") is False


def test_classify_ticket_p1_degraded_golden():
    task = _task("classify_ticket_p1_degraded")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "P0") is False


def test_extract_ord_four_digits_only_golden():
    task = _task("extract_ord_four_digits_only")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, '["ORD-10001"]') is False


def test_json_address_comma_in_name_golden():
    task = _task("json_address_comma_in_name")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, '{"name": "Jane Doe"}') is False


def test_dedupe_emails_strip_plus_tags_golden():
    task = _task("dedupe_emails_strip_plus_tags")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, '["a@x.com", "b@y.com"]') is False


def test_csv_markdown_ragged_row_golden():
    task = _task("csv_markdown_ragged_row")
    assert verify_output(task, golden_output(task)) is True
    assert verify_output(task, "| sku | qty |\n| --- | --- |") is False


def test_business_days_between_golden():
    task = _task("business_days_between")
    assert verify_output(task, golden_output(task)) is True


def test_merge_touching_intervals_golden():
    task = _task("merge_touching_intervals")
    assert verify_output(task, golden_output(task)) is True


def test_hard_yaml_has_no_duplicate_ids():
    raw = yaml.safe_load(HARD_TASKS_PATH.read_text(encoding="utf-8"))
    ids = [item["id"] for item in raw["tasks"]]
    assert len(ids) == len(set(ids))