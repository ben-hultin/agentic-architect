from pathlib import Path

from tasks_util import load_tasks
from verify_util import golden_output, verify_output, wrong_output

TASKS_PATH = Path(__file__).resolve().parent / "tasks" / "task_set.yaml"


def test_task_set_has_ten_unique_ids():
    tasks = load_tasks(TASKS_PATH)
    ids = [task.id for task in tasks]
    assert len(ids) == 10
    assert len(set(ids)) == 10


def test_golden_outputs_pass_and_wrong_outputs_fail():
    for task in load_tasks(TASKS_PATH):
        assert verify_output(task, golden_output(task)) is True, task.id
        assert verify_output(task, wrong_output(task)) is False, task.id
