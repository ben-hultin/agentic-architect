from pathlib import Path

import yaml

from models import TaskSpec
from verify_python_golden_util import has_python_golden

VERIFIERS = frozenset({"exact", "json", "set", "python"})


def load_tasks(path: Path) -> tuple[TaskSpec, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tasks: list[TaskSpec] = []
    for item in raw["tasks"]:
        _validate_task(item)
        cases = item.get("python_cases")
        python_cases = tuple(cases) if cases else None
        tasks.append(
            TaskSpec(
                id=item["id"],
                title=item["title"],
                prompt=item["prompt"].strip() + "\n",
                verifier=item["verifier"],
                expected=item.get("expected"),
                python_function=item.get("python_function"),
                python_cases=python_cases,
            )
        )
    return tuple(tasks)


def _validate_task(item: dict) -> None:
    task_id = item["id"]
    verifier = item["verifier"]
    if verifier not in VERIFIERS:
        raise ValueError(f"task {task_id}: unknown verifier {verifier!r}")
    if verifier == "python":
        _validate_python(task_id, item)
        return
    if item.get("expected") is None:
        raise ValueError(f"task {task_id}: expected is required for verifier {verifier}")


def _validate_python(task_id: str, item: dict) -> None:
    fn = item.get("python_function")
    cases = item.get("python_cases")
    if not fn or not cases:
        raise ValueError(f"task {task_id}: python tasks need python_function and python_cases")
    if not has_python_golden(fn):
        raise ValueError(f"task {task_id}: no golden implementation for {fn!r}")
