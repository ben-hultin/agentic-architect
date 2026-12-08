from pathlib import Path

from tasks_util import load_tasks
from verify_util import golden_output, verify_output

HARD_2 = Path(__file__).resolve().parents[1] / "cost-per-verified-success" / "tasks" / "task_set_hard_2.yaml"


def test_hard_2_loads_and_golden_answers_pass():
    tasks = load_tasks(HARD_2)
    assert len(tasks) == 10
    assert tasks[0].id == "invoice_due_after_stacked_adjustments"
    for task in tasks:
        assert verify_output(task, golden_output(task)) is True, task.id
