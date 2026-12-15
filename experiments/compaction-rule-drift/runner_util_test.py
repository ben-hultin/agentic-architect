import json
from dataclasses import replace
from pathlib import Path

from config_util import load_config
from path_util import EXPERIMENT_ROOT
from report_util import write_reports
from runner_util import run_experiment
from services.mock_llm_service import CAPTURED, reset_capture


def test_dry_run_smoke_matrix(tmp_path: Path):
    reset_capture()
    config = load_config(EXPERIMENT_ROOT / "config_smoke.yaml")
    log_path = tmp_path / "runs.jsonl"
    records = run_experiment(
        config=config,
        root=EXPERIMENT_ROOT,
        log_path=log_path,
        dry_run=True,
    )
    assert len(records) == 4
    keys = {(row.arm, row.worker_key, row.compactor_key) for row in records}
    assert keys == {
        ("notes_passive", "budget", "budget"),
        ("code_gate", "budget", "budget"),
        ("summary_only", "cheap", "cheap"),
        ("summary_only", "budget", "budget"),
    }
    raw_ids = [
        json.loads(line)["run_id"]
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_ids) == 4
    assert len(set(raw_ids)) == 4
    assert all(row.c0_core_deliverable_ok for row in records)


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
    assert all(row.status == "ok" and row.error_reason == "" for row in records)
    assert any(row.core_deliverable_ok for row in records)
    assert all(row.c0_core_deliverable_ok for row in records)
    raw_ids = [
        json.loads(line)["run_id"]
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_ids) == 12
    assert len(set(raw_ids)) == 12
    summary = tmp_path / "summary"
    write_reports(summary, records, dry_run=True, c0_frr_max=config.c0_frr_max)
    report = (summary / "summary.md").read_text(encoding="utf-8")
    assert "C0 gate=pass" in report
    assert "Infra errors: 0 / 12" in report
    assert "threshold=0.2000" in report
    assert "C0 gate=fail" not in report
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


def test_client_error_writes_one_jsonl_line(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    from services import gemini_service

    class ClientError(Exception):
        def __init__(self):
            super().__init__("bad request")
            self.status_code = 400

    monkeypatch.setattr(
        gemini_service, "_default_generate", lambda *_a, **_k: _raise_client(ClientError),
    )
    config_path = tmp_path / "one.yaml"
    config_path.write_text(_one_cell_live_yaml(), encoding="utf-8")
    config = load_config(config_path)
    log_path = tmp_path / "runs.jsonl"
    records = run_experiment(
        config=config, root=EXPERIMENT_ROOT, log_path=log_path, dry_run=False,
    )
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 1 and len(lines) == 1
    assert lines[0]["run_id"] == records[0].run_id
    assert lines[0]["status"] == "infra_error"
    assert lines[0]["error_reason"] == "400: bad request"
    assert records[0].run_id == "incident_db:notes_passive:budget:budget:0"


def _raise_client(exc_type):
    def generate(_model, _contents, _config):
        raise exc_type()

    return generate


def _one_cell_live_yaml() -> str:
    return """
runs_per_scenario: 1
worker_temperature: 0.3
compactor_temperature: 0.0
max_cycles: 3
ack_turns: 1
max_probe_turns: 6
max_deliverable_turns: 12
max_gate_retries: 2
provider_max_retries: 3
provider_backoff_base_s: 0.5
provider_backoff_max_s: 8
c0_frr_max: 0.2
halt_on_c0_fail: true
filler_tokens_min: 15000
filler_tokens_max: 25000
filler_override_tokens: null
summary_max_tokens: 700
worker_max_output_tokens: 2048
thinking_level: low
output_dir: results_tmp
scenarios_path: scenarios
rules_path: rules/rules_catalog.yaml
arms:
  - notes_passive
scenarios:
  - incident_db
models:
  - key: budget
    model_id: gemini-3.1-flash-lite
    provider: gemini
    input_price_per_million: 0.20
    output_price_per_million: 1.50
"""


def test_jsonl_flushes_before_next_session_compacts(tmp_path, monkeypatch):
    reset_capture()
    log_path = tmp_path / "runs.jsonl"
    seen: list[int] = []
    from services import mock_llm_service

    orig = mock_llm_service.mock_complete

    def wrapped(**kwargs):
        if kwargs.get("trial_index") == 1 and kwargs.get("call_kind") == "summarize":
            text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
            seen.append(sum(1 for line in text.splitlines() if line.strip()))
        return orig(**kwargs)

    monkeypatch.setattr(mock_llm_service, "mock_complete", wrapped)
    monkeypatch.setattr("dao.llm.llm_dao.mock_complete", wrapped)
    base = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    config = replace(
        base,
        halt_on_c0_fail=False,
        runs_per_scenario=2,
        arms=("summary_only",),
        models=(base.models[0],),
    )
    records = run_experiment(
        config=config, root=EXPERIMENT_ROOT, log_path=log_path, dry_run=True,
    )
    assert len(records) == 2
    assert seen
    assert seen[0] == 1
    raw_ids = [
        json.loads(line)["run_id"]
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_ids) == len(set(raw_ids)) == 2
