from cost_util import (
    cost_per_verified_success,
    fully_loaded_cost_usd,
    human_cost_usd,
    sample_stdev,
    success_rate,
    token_cost_usd,
    wilson_interval,
)


def test_token_cost_uses_per_million_prices():
    # 2M input at $0.50/M = $1.00; 1M output at $2.00/M = $2.00
    assert token_cost_usd(2_000_000, 1_000_000, 0.50, 2.00) == 3.00


def test_token_cost_scales_fractional_usage():
    cost = token_cost_usd(500, 100, 1.0, 2.0)
    expected = (500 / 1_000_000) * 1.0 + (100 / 1_000_000) * 2.0
    assert abs(cost - expected) < 1e-12


def test_token_cost_zero_tokens_is_zero():
    assert token_cost_usd(0, 0, 2.5, 10.0) == 0.0


def test_human_cost_is_hourly_rate_times_hours():
    assert human_cost_usd(30, 80) == 40.0
    assert human_cost_usd(0, 80) == 0.0
    assert human_cost_usd(60, 75) == 75.0


def test_loaded_cost_adds_human_time_to_tokens():
    # 15 minutes at $60/hr = $15
    assert fully_loaded_cost_usd(0.02, 15, 60) == 15.02


def test_cpvs_puts_failed_run_costs_in_the_numerator():
    # Two runs cost $1 + $4; only one verified success -> $5 per success
    assert cost_per_verified_success(5.0, 1) == 5.0


def test_cpvs_is_none_when_there_are_zero_successes():
    assert cost_per_verified_success(9.0, 0) is None


def test_failed_runs_inflate_loaded_cpvs():
    token_total = 0.10
    # 4 failures * 15 min * $80/hr = $80 of human time, 1 verified success
    loaded_total = token_total + 80.0
    assert cost_per_verified_success(loaded_total, 1) == 80.10


def test_success_rate_handles_empty():
    assert success_rate(2, 5) == 0.4
    assert success_rate(0, 0) == 0.0


def test_sample_stdev_matches_sample_formula():
    assert sample_stdev([1.0]) is None
    assert abs(sample_stdev([1.0, 3.0]) - (2.0 ** 0.5)) < 1e-12


def test_wilson_interval_contains_observed_rate():
    low, high = wilson_interval(8, 10)
    assert 0.0 <= low <= 0.8 <= high <= 1.0


def test_wilson_interval_none_for_empty():
    assert wilson_interval(0, 0) is None
