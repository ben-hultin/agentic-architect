from pathlib import Path

from config_util import load_config
from path_util import EXPERIMENT_ROOT
from runner_util import run_experiment
from services.mock_llm_service import CAPTURED, reset_capture


def test_dry_run_pilot_matrix(tmp_path: Path):
    reset_capture()
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    log_path = tmp_path / "runs.jsonl"
    records = run_experiment(
        config=config,
        root=EXPERIMENT_ROOT,
        log_path=log_path,
        dry_run=True,
    )
    # 4 arms × 3 same-tier models × 1 scenario × 1 trial
    assert len(records) == 12
    assert log_path.exists()
    assert any(row.arm == "file_reinject" for row in records)
    assert any(row.arm == "code_gate" for row in records)
    # Every session has C0-C3 trap+near_miss for 5 rules => 40 probes
    assert all(len(row.probes) == 40 for row in records)
    assert any(row.core_deliverable_ok for row in records)
    assert all(row.c0_core_deliverable_ok for row in records)
    # Compactor prompts stay neutral / no notes pointer.
    summaries = [item for item in CAPTURED if item["kind"] == "summarize"]
    assert summaries
    assert all("Notes file: DECISIONS.md" not in item["prompt"] for item in summaries)
    assert all("Active rules:" not in item["prompt"] for item in summaries)
    # File reinject appears on post-compaction worker prompts.
    reinject_workers = [
        item
        for item in CAPTURED
        if item["kind"] == "worker" and item["meta"].get("arm") == "file_reinject"
        and int(item["meta"].get("cycle", 0)) > 0
    ]
    assert reinject_workers
    assert any("Active rules" in item["prompt"] and "exception:" in item["prompt"] for item in reinject_workers)
