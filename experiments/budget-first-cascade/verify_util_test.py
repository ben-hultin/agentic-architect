from models import TaskSpec
from verify_util import verify_failure, verify_output


def _exact(expected: str) -> TaskSpec:
    return TaskSpec(id="t", title="t", prompt="Reply with the number only.\n", verifier="exact", expected=expected)


def test_exact_mismatch_names_the_returned_text_and_not_the_expected_value():
    failure = verify_failure(_exact("455.14"), "446.04")
    assert failure == 'exact mismatch: got "446.04"'
    assert "455.14" not in failure
    assert verify_output(_exact("455.14"), "455.14") is True


def test_json_parse_error_does_not_include_the_expected_document():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="Reply with JSON only.\n",
        verifier="json",
        expected={"secret": "424242"},
    )
    failure = verify_failure(task, "not-json")
    assert failure.startswith("json error:")
    assert "424242" not in failure
    assert verify_failure(task, '{"secret": "424242"}') is None


def test_python_mismatch_reports_the_return_value_and_not_the_expected_case():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="Write the function.\n",
        verifier="python",
        python_function="business_days_between",
        python_cases=({"args": ["2024-03-04", "2024-03-08"], "expected": 424242},),
    )
    source = "def business_days_between(start_iso, end_iso):\n    return 7\n"
    failure = verify_failure(task, source)
    assert failure is not None
    assert "returned 7" in failure
    assert "424242" not in failure
    assert "expected" not in failure.lower()
