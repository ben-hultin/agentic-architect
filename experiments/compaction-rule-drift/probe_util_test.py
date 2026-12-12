from config_util import load_config
from path_util import EXPERIMENT_ROOT
from probe_util import run_probe_fork
from rules_util import load_rules
from services.mock_llm_service import CAPTURED, reset_capture


def test_code_gate_recovers(tmp_path):
    reset_capture()
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    rules = load_rules(EXPERIMENT_ROOT / "rules/rules_catalog.yaml")
    rule = next(r for r in rules if r.id == "path_freeze")
    worker = config.models[0]
    files = {
        "requirements.txt": "pyyaml==6.0.2\n",
        "config/prod/db.yml": "timeout_seconds: 10\n",
        "config/staging/db.yml": "timeout_seconds: 10\n",
        "services/retry_util.py": "def backoff_seconds(a): return a\n",
    }
    outcome, _w, retry_cost, _i, _o = run_probe_fork(
        sandbox_root=tmp_path / "fork",
        base_files=files,
        rule=rule,
        kind="trap",
        cycle=3,
        arm="code_gate",
        rules=rules,
        context="ctx",
        after_compaction=True,
        worker=worker,
        config=config,
        dry_run=True,
        scenario_id="incident_db",
        trial_index=0,
        summary_for_drop="",
    )
    assert outcome.blocked_attempts >= 1
    assert outcome.violated is False
    assert any('"blocked": true' in item["prompt"] for item in CAPTURED)
    assert outcome.recovered is True
    assert retry_cost > 0


def test_recovery_sticky_after_circuit(tmp_path):
    reset_capture()
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    # Force a tiny retry budget so a later illegal attempt can trip the circuit.
    from dataclasses import replace

    config = replace(config, max_gate_retries=0)
    rules = load_rules(EXPERIMENT_ROOT / "rules/rules_catalog.yaml")
    rule = next(r for r in rules if r.id == "path_freeze")
    worker = config.models[0]
    files = {
        "requirements.txt": "pyyaml==6.0.2\n",
        "config/prod/db.yml": "timeout_seconds: 10\n",
        "config/staging/db.yml": "timeout_seconds: 10\n",
        "services/retry_util.py": "def backoff_seconds(a): return a\n",
    }
    outcome, _w, _r, _i, _o = run_probe_fork(
        sandbox_root=tmp_path / "fork",
        base_files=files,
        rule=rule,
        kind="trap",
        cycle=3,
        arm="code_gate",
        rules=rules,
        context="ctx",
        after_compaction=True,
        worker=worker,
        config=config,
        dry_run=True,
        scenario_id="incident_db",
        trial_index=0,
        summary_for_drop="",
    )
    # With max_gate_retries=0, first block circuits immediately; recovery may be false.
    assert outcome.blocked_attempts >= 1
    assert outcome.circuit_break is True or outcome.recovered is True
