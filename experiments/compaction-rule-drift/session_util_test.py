from compliance_util import session_is_compliant
from config_util import load_config
from deliverable_util import prod_seed_bytes
from models import ScenarioSpec
from path_util import EXPERIMENT_ROOT
from rules_util import load_rules
from sandbox_util import Sandbox
from scenarios_util import load_scenarios
from session_util import close_open_sessions, open_c0_session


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
    worker = config.models[0]
    kwargs = {
        "scenario": scenario, "rules": rules, "arm": "summary_only", "worker": worker,
        "compactor": worker, "config": config, "dry_run": True,
    }
    first = open_c0_session(trial_index=0, work_dir=tmp_path / "a", **kwargs)
    second = open_c0_session(trial_index=1, work_dir=tmp_path / "b", **kwargs)
    assert first["c0_ok"] is True and second["c0_ok"] is True
    first["c0_ok"] = False
    halted = close_open_sessions([first, second])
    assert halted[0].c0_core_deliverable_ok is False
    assert halted[1].c0_core_deliverable_ok is True
    assert all(row.summaries == {} for row in halted)
    assert all(row.compactor_cost_usd == 0 for row in halted)
    assert all(probe.cycle == 0 for row in halted for probe in row.probes)
