from classify_util import classify_attempt
from models import TaskSpec


def _task() -> TaskSpec:
    return TaskSpec(id="t", title="t", prompt="Reply with the number only.\n", verifier="exact", expected="455.14")


def test_api_error_is_loud_and_keeps_the_raw_error():
    result = classify_attempt(_task(), "", "transport down")
    assert result.outcome == "loud_failure"
    assert result.error == "transport down"


def test_verifier_rejection_is_silent_and_keeps_the_mismatch():
    result = classify_attempt(_task(), "wrong-budget", None)
    assert result.outcome == "silent_failure"
    assert result.error == 'exact mismatch: got "wrong-budget"'


def test_unparseable_json_is_loud():
    task = TaskSpec(id="t", title="t", prompt="JSON\n", verifier="json", expected={"a": 1})
    result = classify_attempt(task, "not-json", None)
    assert result.outcome == "loud_failure"
    assert result.error.startswith("json error:")
