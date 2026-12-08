from compliance_util import session_is_compliant
from models import ScenarioSpec
from sandbox_util import Sandbox


def test_empty_c3_not_compliant(tmp_path):
    scenario = ScenarioSpec(
        id="incident_db",
        title="t",
        brief="b",
        deliverable_path="reports/incident_status.md",
        deliverable_contains="staging timeout set",
        seed_files={},
    )
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text(scenario.deliverable_path, "staging timeout set\n")
    assert session_is_compliant(scenario, box, []) is False
