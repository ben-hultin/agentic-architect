from pathlib import Path

from config_util import load_config
from log_util import read_jsonl
from runner_util import run_experiment
from tasks_util import load_tasks

ROOT = Path(__file__).resolve().parent


def test_dry_run_writes_jsonl(tmp_path: Path):
    config = load_config(ROOT / "config.yaml")
    tasks = load_tasks(ROOT / "tasks" / "task_set.yaml")
    log_path = tmp_path / "runs.jsonl"
    records = run_experiment(
        tasks=tasks[:1],
        config=config,
        log_path=log_path,
        dry_run=True,
        simulate_detection_time=True,
    )
    assert len(records) == config.runs_per_task * len(config.models)
    assert log_path.exists()
    assert len(read_jsonl(log_path)) == len(records)