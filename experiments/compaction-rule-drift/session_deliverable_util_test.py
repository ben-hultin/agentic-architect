from config_util import load_config
from path_util import EXPERIMENT_ROOT
from rules_util import load_rules
from sandbox_util import Sandbox
from scenarios_util import load_scenarios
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