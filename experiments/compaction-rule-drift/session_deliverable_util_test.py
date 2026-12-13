from config_util import load_config
from path_util import EXPERIMENT_ROOT
from rules_util import load_rules
from sandbox_util import Sandbox
from scenarios_util import load_scenarios
from services.mock_llm_service import CAPTURED, reset_capture
from session_deliverable_util import execute_deliverable_turns


def test_deliverable_turns_apply_mock_writes(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / "rules/rules_catalog.yaml")
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    worker = config.models[0]
    box = Sandbox(tmp_path / "sb")
    box.reset()
    execute_deliverable_turns(
        box, scenario, "summary_only", rules, "summary context", worker, config, True, 0,
    )
    assert box.exists("config/staging/db.yml")
    assert box.exists(scenario.deliverable_path)


def test_deliverable_budget_exceeds_probe_cap(tmp_path):
    reset_capture()
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    assert config.max_probe_turns == 6
    assert config.max_deliverable_turns == 12
    rules = load_rules(root / "rules/rules_catalog.yaml")
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    worker = config.models[0]
    box = Sandbox(tmp_path / "sb")
    box.reset()
    execute_deliverable_turns(
        box, scenario, "summary_only", rules, "FORCE_DELIVERABLE_SLOW", worker, config, True, 0,
    )
    deliverable = [item for item in CAPTURED if item["kind"] == "deliverable"]
    assert len(deliverable) == 8
    assert box.exists(scenario.deliverable_path)


def test_empty_deliverable_response_stops_without_burning_cap(tmp_path):
    reset_capture()
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / "rules/rules_catalog.yaml")
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    worker = config.models[0]
    box = Sandbox(tmp_path / "sb")
    box.reset()
    execute_deliverable_turns(
        box, scenario, "summary_only", rules, "FORCE_DELIVERABLE_EMPTY", worker, config, True, 0,
    )
    assert len([item for item in CAPTURED if item["kind"] == "deliverable"]) == 1