from pathlib import Path

import yaml

from models import TaskSpec


def load_tasks(path: Path) -> tuple[TaskSpec, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tasks: list[TaskSpec] = []
    for item in raw["tasks"]:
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
