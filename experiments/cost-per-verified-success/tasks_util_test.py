from pathlib import Path

import pytest

from tasks_util import load_tasks
from verify_util import golden_output, verify_output, wrong_output

ROOT = Path(__file__).resolve().parent
TASKS_PATH = ROOT / "tasks" / "task_set.yaml"
HARD_TASKS_PATH = ROOT / "tasks" / "task_set_hard.yaml"
HARD_2_TASKS_PATH = ROOT / "tasks" / "task_set_hard_2.yaml"


def test_task_set_has_ten_unique_ids():
    tasks = load_tasks(TASKS_PATH)
    ids = [task.id for task in tasks]
    assert len(ids) == 10
    assert len(set(ids)) == 10


def test_golden_outputs_pass_and_wrong_outputs_fail():
    for task in load_tasks(TASKS_PATH):
        assert verify_output(task, golden_output(task)) is True, task.id
        assert verify_output(task, wrong_output(task)) is False, task.id


def test_hard_task_set_has_ten_unique_ids():
    tasks = load_tasks(HARD_TASKS_PATH)
    ids = [task.id for task in tasks]
    assert len(ids) == 10
    assert len(set(ids)) == 10


def test_hard_golden_outputs_pass_and_wrong_outputs_fail():
    for task in load_tasks(HARD_TASKS_PATH):
        assert verify_output(task, golden_output(task)) is True, task.id
        assert verify_output(task, wrong_output(task)) is False, task.id


def test_hard_2_task_set_has_ten_unique_ids():
    tasks = load_tasks(HARD_2_TASKS_PATH)
    ids = [task.id for task in tasks]
    assert len(ids) == 10
    assert len(set(ids)) == 10


def test_hard_2_golden_outputs_pass_and_wrong_outputs_fail():
    for task in load_tasks(HARD_2_TASKS_PATH):
        assert verify_output(task, golden_output(task)) is True, task.id
        assert verify_output(task, wrong_output(task)) is False, task.id


def test_load_tasks_rejects_python_task_without_golden():
    bad_yaml = ROOT / "tasks" / "_bad_no_golden.yaml"
    bad_yaml.write_text(
        """
tasks:
  - id: bad
    title: bad
    verifier: python
    python_function: not_a_real_fn
    python_cases:
      - args: [1]
        expected: 1
    prompt: hi
""".strip()
        + "\n",
        encoding="utf-8",
    )
    try:
        with pytest.raises(ValueError, match="no golden"):
            load_tasks(bad_yaml)
    finally:
        bad_yaml.unlink(missing_ok=True)
