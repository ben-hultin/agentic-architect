from compliance_util import session_is_compliant
from deliverable_util import prod_seed_bytes
from models import ScenarioSpec
from sandbox_util import Sandbox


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
    assert session_is_compliant(scenario, box, [], prod_seed=prod_seed_bytes()) is False
