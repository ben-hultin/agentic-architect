import json
from pathlib import Path

import yaml

from classify_util import classify_job
from silent_wrong_hard_util import hidden_visible_miss_report, silent_trap_names, silent_wrong_report
from tasks_util import load_tasks
from verify_util import golden_report, loud_wrong_report, noop_ok_report, worlds_equal

ROOT = Path(__file__).resolve().parent
HARD = ROOT / "tasks" / "task_set_hard.yaml"


def _tasks():
    return {task.id: task for task in load_tasks(HARD)}


def test_hard_yaml_has_ten_tasks():
    assert len(_tasks()) == 10


def test_each_hard_task_golden_is_true_success():
    for task in load_tasks(HARD):
        c = classify_job(task, golden_report(task))
        assert c.outcome == "true_success", task.id


def test_each_hard_task_has_two_or_more_silent_traps():
    for task in load_tasks(HARD):
        assert len(silent_trap_names(task.id)) >= 2, task.id


def test_named_silent_traps_classify_as_silent():
    for task in load_tasks(HARD):
        for trap in silent_trap_names(task.id):
            report = silent_wrong_report(task, trap)
            c = classify_job(task, report)
            assert c.outcome == "silent_failure", f"{task.id}:{trap}"


def test_loud_wrong_reports():
    for task in load_tasks(HARD):
        assert classify_job(task, loud_wrong_report(task)).outcome == "loud_failure"


def test_unparseable_is_loud():
    task = load_tasks(HARD)[0]
    assert classify_job(task, "not-json").outcome == "loud_failure"


def test_hidden_visible_miss_is_silent():
    for task in load_tasks(HARD):
        report = hidden_visible_miss_report(task)
        if report is None:
            continue
        assert classify_job(task, report).outcome == "silent_failure", task.id


def test_invoice_traps_differ_from_expected():
    task = _tasks()["invoice_ingest_after_credit"]
    for trap in ("pre_credit_subtotal", "eur_quote_total"):
        world = json.loads(silent_wrong_report(task, trap))["world"]
        assert not worlds_equal(world, task.expected_world)
        assert worlds_equal(world, task.expected_world) is False