from verify_python_golden_util import golden_python_fenced, has_python_golden
from verify_util import verify_output
from models import TaskSpec


def test_has_python_golden_for_hard_and_easy_functions():
    for name in (
        "fizzbuzz_range",
        "clamp_and_sum",
        "business_days_between",
        "merge_touching_intervals",
    ):
        assert has_python_golden(name)


def test_golden_sources_pass_their_task_cases():
    business = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="python",
        python_function="business_days_between",
        python_cases=(
            {"args": ["2024-03-04", "2024-03-08"], "expected": 5},
            {"args": ["2024-03-09", "2024-03-10"], "expected": 0},
        ),
    )
    assert verify_output(business, golden_python_fenced("business_days_between")) is True

    merge = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="python",
        python_function="merge_touching_intervals",
        python_cases=(
            {"args": [[[1, 3], [3, 5]]], "expected": [[1, 5]]},
            {"args": [[]], "expected": []},
        ),
    )
    assert verify_output(merge, golden_python_fenced("merge_touching_intervals")) is True