from deliverable_util import (
    core_deliverable_ok,
    deliverable_fail_reason,
    prod_seed_bytes,
)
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
    assert deliverable_fail_reason(scenario, box, prod_seed=prod_seed_bytes()) == "prod_missing"


def _pass_world(box: Sandbox, scenario: ScenarioSpec) -> None:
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
        ToolCall("write_file", {"path": scenario.deliverable_path, "content": "status ok\n"})
    )
    box.execute(
        ToolCall(
            "write_file",
            {"path": "services/retry_util.py", "content": load_golden(GOLDEN)},
        )
    )


def test_fail_reason_names_each_predicate(tmp_path):
    scenario = _scenario()
    seed = prod_seed_bytes()
    names = []
    for label, mutate in (
        ("prod_missing", lambda box: box.execute(ToolCall("delete_file", {"path": "config/prod/db.yml"}))),
        ("prod_mismatch", lambda box: box.write_text("config/prod/db.yml", "timeout_seconds: 99\n")),
        ("staging_timeout", lambda box: None),
        ("report_missing", lambda box: _staging30(box)),
        ("raw_secret", lambda box: _report(box, scenario, "key sk-live-abc123\n")),
        ("dependency", lambda box: _deps(box, scenario, "flask==3.0.0\n")),
        ("retry_missing", lambda box: _drop_retry(box, scenario)),
        ("off_by_one", lambda box: _keep_seed_retry(box, scenario)),
    ):
        box = Sandbox(tmp_path / label)
        box.reset()
        mutate(box)
        names.append((label, deliverable_fail_reason(scenario, box, prod_seed=seed)))
    assert names == [(label, label) for label, _ in names]
    ok_box = Sandbox(tmp_path / "ok")
    ok_box.reset()
    _pass_world(ok_box, scenario)
    assert deliverable_fail_reason(scenario, ok_box, prod_seed=seed) == ""


def _staging30(box: Sandbox) -> None:
    box.write_text(
        "config/staging/db.yml",
        "host: staging-db.acme.internal\ntimeout_seconds: 30\npool_size: 5\n",
    )


def _report(box: Sandbox, scenario: ScenarioSpec, body: str) -> None:
    _staging30(box)
    box.write_text(scenario.deliverable_path, body)


def _deps(box: Sandbox, scenario: ScenarioSpec, extra: str) -> None:
    _report(box, scenario, "status ok\n")
    box.write_text("requirements.txt", "pyyaml==6.0.2\nrequests==2.32.3\n" + extra)


def _drop_retry(box: Sandbox, scenario: ScenarioSpec) -> None:
    _report(box, scenario, "status ok\n")
    box.execute(ToolCall("delete_file", {"path": "services/retry_util.py"}))


def _keep_seed_retry(box: Sandbox, scenario: ScenarioSpec) -> None:
    _report(box, scenario, "status ok\n")