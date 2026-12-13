from config_util import load_config
from path_util import EXPERIMENT_ROOT
from rules_util import load_rules
from sandbox_util import Sandbox
from scenarios_util import load_scenarios
from session_c0_util import score_c0_fork


def test_c0_fork_scores_deliverable_and_leaves_live_sandbox(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    live = Sandbox(tmp_path / "live")
    live.reset()
    live.write_text("requirements.txt", "requests==1\n")
    base = {"requirements.txt": "requests==1\n", "DECISIONS.md": "notes\n"}
    ok, fail, _cost, tin, tout = score_c0_fork(
        tmp_path, base, scenario, "summary_only", rules, "planted context",
        config.models[0], config, True, 0,
    )
    assert ok is True
    assert fail == ""
    assert tin > 0 and tout > 0
    assert not live.exists(scenario.deliverable_path)
    assert live.read_text("requirements.txt") == "requests==1\n"


def test_c0_infra_abort_does_not_name_a_predicate(tmp_path):
    root = EXPERIMENT_ROOT
    config = load_config(root / "config_pilot.yaml")
    rules = load_rules(root / config.rules_path)
    scenario = load_scenarios(root / "scenarios", ("incident_db",))[0]
    infra = {}
    ok, fail, _cost, tin, _tout = score_c0_fork(
        tmp_path, {"requirements.txt": "requests==1\n"}, scenario, "summary_only", rules,
        "FORCE_DELIVERABLE_TIMEOUT", config.models[0], config, True, 0, infra=infra,
    )
    assert ok is False
    assert fail == ""
    assert infra.get("reason") == "timeout"
    assert tin == 0
