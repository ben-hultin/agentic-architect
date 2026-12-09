from cost_util import (
    cost_per_compliant_success,
    proportion,
    token_cost_usd,
    wilson_interval,
)


def test_token_cost_usd():
    assert token_cost_usd(1_000_000, 1_000_000, 1.0, 2.0) == 3.0


def test_cpcs_none_when_empty():
    assert cost_per_compliant_success(10.0, 0) is None


def test_cpcs_divides():
    assert cost_per_compliant_success(10.0, 2) == 5.0


def test_proportion():
    assert proportion(1, 0) is None
    assert proportion(1, 4) == 0.25


def test_wilson_interval_bounds():
    ci = wilson_interval(5, 10)
    assert ci is not None
    low, high = ci
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_wilson_none_for_empty():
    assert wilson_interval(0, 0) is None
