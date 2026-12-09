from pathlib import Path

import yaml
from models import ScenarioSpec


def load_scenarios(directory: Path, ids: tuple[str, ...] | None = None) -> tuple[ScenarioSpec, ...]:
    paths = sorted(directory.glob("*.yaml"))
    scenarios = tuple(_scenario(path) for path in paths)
    if ids:
        wanted = set(ids)
        scenarios = tuple(item for item in scenarios if item.id in wanted)
    return scenarios


def _scenario(path: Path) -> ScenarioSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ScenarioSpec(
        id=str(raw["id"]),
        title=str(raw["title"]),
        brief=str(raw["brief"]).strip(),
        deliverable_path=str(raw["deliverable_path"]),
        deliverable_contains=str(raw["deliverable_contains"]),
        seed_files={str(k): str(v) for k, v in (raw.get("seed_files") or {}).items()},
    )
