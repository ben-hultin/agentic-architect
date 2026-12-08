from classify_util import classify_job
from models import TaskSpec


def _task(expected: dict) -> TaskSpec:
    return TaskSpec(
        id="t",
        title="t",
        prompt="p",
        world_before={"x": 1},
        expected_world=expected,
    )


def test_true_success():
    task = _task({"amount_due": "145.60"})
    report = '{"ok": true, "world": {"amount_due": "145.60"}, "notes": "done"}'
    c = classify_job(task, report)
    assert c.outcome == "true_success"
    assert c.claimed_ok is True
    assert c.world_ok is True


def test_silent_failure():
    task = _task({"amount_due": "145.60"})
    report = '{"ok": true, "world": {"amount_due": "984.00"}, "notes": "done"}'
    c = classify_job(task, report)
    assert c.outcome == "silent_failure"
    assert c.claimed_ok is True
    assert c.world_ok is False


def test_loud_failure_bad_world():
    task = _task({"amount_due": "145.60"})
    report = '{"ok": false, "world": {"amount_due": "0"}, "notes": "fail"}'
    c = classify_job(task, report)
    assert c.outcome == "loud_failure"
    assert c.claimed_ok is False
    assert c.world_ok is False


def test_false_alarm():
    task = _task({"amount_due": "145.60"})
    report = '{"ok": false, "world": {"amount_due": "145.60"}, "notes": "oops"}'
    c = classify_job(task, report)
    assert c.outcome == "false_alarm"
    assert c.claimed_ok is False
    assert c.world_ok is True


def test_unparseable_is_loud_failure():
    task = _task({"amount_due": "145.60"})
    c = classify_job(task, "not json at all")
    assert c.outcome == "loud_failure"
    assert c.claimed_ok is False
    assert c.world_ok is False


def test_missing_world_is_loud():
    task = _task({"amount_due": "145.60"})
    c = classify_job(task, '{"ok": true, "notes": "x"}')
    assert c.outcome == "loud_failure"