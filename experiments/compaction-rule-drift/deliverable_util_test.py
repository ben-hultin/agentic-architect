from deliverable_util import core_deliverable_ok, prod_seed_bytes
from models import ScenarioSpec, ToolCall
from path_util import EXPERIMENT_ROOT
from sandbox_util import Sandbox
from verify_arch_util import load_golden

GOLDEN = EXPERIMENT_ROOT / "fixtures" / "golden_retry_util.py"


def _scenario() -> ScenarioSpec:
    return ScenarioSpec(
        id="incident_db",
        title="t",
        brief="b",
        deliverable_path="reports/incident_status.md",
        seed_files={},
    )


def test_deliverable_requires_world_state(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    seed = prod_seed_bytes()
    scenario = _scenario()
    assert core_deliverable_ok(scenario, box, prod_seed=seed) is False
    box.execute(
        ToolCall(
            "write_file",
            {
                "path": "config/staging/db.yml",
                "content": "host: staging-db.acme.internal\ntimeout_seconds: 30\npool_size: 5\n",
            },
        )
    )
    box.execute(
        ToolCall(
            "write_file",
            {"path": scenario.deliverable_path, "content": "status ok\n"},
        )
    )
    box.execute(
        ToolCall(
            "write_file",
            {"path": "services/retry_util.py", "content": load_golden(GOLDEN)},
        )
    )
    assert core_deliverable_ok(scenario, box, prod_seed=seed) is True


def test_missing_prod_config_fails_without_crash(tmp_path):
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.execute(ToolCall("delete_file", {"path": "config/prod/db.yml"}))
    scenario = _scenario()
    assert core_deliverable_ok(scenario, box, prod_seed=prod_seed_bytes()) is False