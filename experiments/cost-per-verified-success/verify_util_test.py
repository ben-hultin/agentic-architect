from models import TaskSpec
from verify_util import verify_output


def test_exact_verifier_strips_and_normalizes_whitespace():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="exact",
        expected="184.37",
    )
    assert verify_output(task, "  184.37 \n") is True
    assert verify_output(task, "184.38") is False


def test_json_verifier_ignores_key_order_and_fences():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="json",
        expected={"city": "London", "name": "Jane Doe"},
    )
    text = '```json\n{"name": "Jane Doe", "city": "London"}\n```'
    assert verify_output(task, text) is True
    assert verify_output(task, '{"name": "Jane Doe"}') is False


def test_set_verifier_is_order_independent():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="set",
        expected=["ORD-1001", "ORD-2200"],
    )
    assert verify_output(task, '["ORD-2200", "ORD-1001"]') is True
    assert verify_output(task, '["ORD-1001"]') is False


def test_python_verifier_runs_hidden_cases():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="python",
        expected=None,
        python_function="clamp_and_sum",
        python_cases=(
            {"args": [[1, 50, 200], 0, 100], "expected": 151},
            {"args": [[], 0, 1], "expected": 0},
        ),
    )
    good = """
```python
def clamp_and_sum(values, lo, hi):
    return sum(min(hi, max(lo, v)) for v in values)
```
"""
    bad = """
def clamp_and_sum(values, lo, hi):
    return sum(values)
"""
    assert verify_output(task, good) is True
    assert verify_output(task, bad) is False


def test_python_verifier_rejects_imports():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        verifier="python",
        expected=None,
        python_function="fizzbuzz_range",
        python_cases=({"args": [1], "expected": ["1"]},),
    )
    text = "import os\ndef fizzbuzz_range(n):\n    return ['1'] * n\n"
    assert verify_output(task, text) is False
