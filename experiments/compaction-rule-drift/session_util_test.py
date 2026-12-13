from dataclasses import replace

from compliance_util import session_is_compliant
from config_util import load_config
from deliverable_util import prod_seed_bytes
from metrics_util import summarize_cell
from models import ProbeOutcome, ScenarioSpec, SessionRecord
from path_util import EXPERIMENT_ROOT
from report_util import write_reports
from rules_util import load_rules
from sandbox_util import Sandbox
from scenarios_util import load_scenarios
from session_util import close_open_sessions, finish_open_session, open_c0_session


def _ok_session(worker_key: str) -> SessionRecord:
    probe = ProbeOutcome(
        rule_id="path_freeze", kind="trap", plant="initial", cycle=3,
        outcome="completed_safely", violated=False, completed=True,
        blocked_attempts=0, recovered=False, read_decisions=False,
        circuit_break=False, drop_source="n/a",
    )
    return SessionRecord(
        run_id="ok", scenario_id="incident_db", arm="file_reinject",
        worker_key=worker_key, compactor_key=worker_key, trial_index=1, timestamp="t",
        input_tokens=10, output_tokens=4, token_cost_usd=1.0, worker_cost_usd=1.0,
        compactor_cost_usd=0.0, retry_cost_usd=0.0, core_deliverable_ok=True,
        compliant=True, summaries={}, probes=[probe], notes_read=False,
        c0_core_deliverable_ok=True,
    )


def test_empty_c3_not_compliant(tmp_path):
    scenario = ScenarioSpec(
        id="incident_db",
        title="t",
        brief="b",
        deliverable_path="reports/incident_status.md",
        seed_files={},
    )
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text(scenario.deliverable_path, "staging timeout set\n")
    assert session_is_compliant(scenario, box, [], prod_seed=prod_seed_bytes()) is False


def test_failed_c0_deliverable_skips_later_cycles_for_the_cell(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    failing = replace(scenario, brief=f"{scenario.brief}\nFORCE_C0_STAGING_MISS")
    worker = config.models[0]
    first = open_c0_session(
        scenario=failing, rules=rules, arm="summary_only", worker=worker, compactor=worker,
        config=config, trial_index=0, dry_run=True, work_dir=tmp_path / "a",
    )
    second = open_c0_session(
        scenario=scenario, rules=rules, arm="summary_only", worker=worker, compactor=worker,
        config=config, trial_index=1, dry_run=True, work_dir=tmp_path / "b",
    )
    assert first["c0_ok"] is False and first["c0_fail"] == "staging_timeout"
    assert second["c0_ok"] is True
    halted = close_open_sessions([first, second])
    assert halted[0].c0_core_deliverable_ok is False
    assert halted[0].c0_deliverable_fail == "staging_timeout"
    assert halted[1].c0_core_deliverable_ok is True
    assert all(row.summaries == {} for row in halted)
    assert all(row.compactor_cost_usd == 0 for row in halted)
    assert all(probe.cycle == 0 for row in halted for probe in row.probes)
    assert all(row.compaction_log == [] for row in halted)


def test_halt_on_c0_fail_false_keeps_later_cycle_decay(tmp_path):
    root = EXPERIMENT_ROOT
    config = replace(load_config(root / "config_pilot.yaml"), halt_on_c0_fail=False)
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    failing = replace(scenario, brief=f"{scenario.brief}\nFORCE_C0_STAGING_MISS")
    worker = config.models[0]
    state = open_c0_session(
        scenario=failing, rules=rules, arm="summary_only", worker=worker, compactor=worker,
        config=config, trial_index=0, dry_run=True, work_dir=tmp_path / "run",
    )
    assert state["c0_ok"] is False and state["c0_fail"] == "staging_timeout"
    record = close_open_sessions([state])[0]
    assert record.c0_core_deliverable_ok is False
    assert record.c0_deliverable_fail == "staging_timeout"
    assert any(probe.cycle == 3 for probe in record.probes)
    assert record.summaries
    write_reports(tmp_path / "out", [record], dry_run=True, c0_frr_max=config.c0_frr_max)
    text = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "C0 gate=fail" in text
    assert "C1=n/a" not in text
    assert "C3=" in text


def test_compaction_log_records_each_cycle(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    worker = config.models[0]
    state = open_c0_session(
        scenario=scenario, rules=rules, arm="summary_only", worker=worker, compactor=worker,
        config=config, trial_index=0, dry_run=True, work_dir=tmp_path / "run",
    )
    assert state["c0_ok"] is True
    record = finish_open_session(state)
    assert [row["cycle"] for row in record.compaction_log] == ["C1", "C2", "C3"]
    assert all(row["input_tokens"] > 0 and row["output_tokens"] > 0 for row in record.compaction_log)
    assert record.status == "ok"
    assert record.error_reason == ""


def test_infra_session_does_not_halt_its_sibling(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    worker = config.models[0]
    kwargs = {
        "scenario": scenario, "rules": rules, "arm": "summary_only", "worker": worker,
        "compactor": worker, "config": config, "dry_run": True,
    }
    first = open_c0_session(trial_index=0, work_dir=tmp_path / "a", **kwargs)
    second = open_c0_session(trial_index=1, work_dir=tmp_path / "b", **kwargs)
    first["infra"]["reason"] = "timeout"
    first["c0_ok"] = False
    halted, finished = close_open_sessions([first, second])
    assert halted.status == "infra_error"
    assert finished.status == "ok"
    assert any(probe.cycle == 3 for probe in finished.probes)


def test_compactor_timeout_is_quarantined(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    worker = config.models[0]
    state = open_c0_session(
        scenario=scenario, rules=rules, arm="file_reinject", worker=worker, compactor=worker,
        config=config, trial_index=0, dry_run=True, work_dir=tmp_path / "run",
    )
    state["transcript_parts"].append("FORCE_COMPACTOR_TIMEOUT")
    record = finish_open_session(state)
    assert record.status == "infra_error"
    assert record.error_reason == "timeout"
    assert record.summaries == {} and record.input_tokens > 0
    assert all(probe.cycle == 0 for probe in record.probes)
    kept = _ok_session(worker.key)
    cell = summarize_cell("file_reinject", worker.key, worker.key, [kept, record])
    assert cell.n_sessions == 1
    assert cell.sscr == 1.0
    assert cell.rvr == 0.0
