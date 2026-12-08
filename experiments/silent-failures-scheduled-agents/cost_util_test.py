import pytest

from cost_util import (
    conditional_silent_rate,
    dashboard_gap,
    detection_cost_usd,
    loaded_silent_cost_usd,
    rate,
    silent_incident_cost_usd,
    wilson_interval,
)


def test_rate():
    assert rate(3, 10) == 0.3
    assert rate(0, 0) == 0.0


def test_conditional_silent_rate():
    assert conditional_silent_rate(silent=2, claimed_ok=5) == 0.4
    assert conditional_silent_rate(silent=1, claimed_ok=0) is None


def test_dashboard_gap():
    assert dashboard_gap(true_success=6, claimed_ok=8, n=10) == pytest.approx(0.2)


def test_detection_and_incident_cost():
    assert detection_cost_usd(2.0, 80.0) == 160.0
    assert silent_incident_cost_usd(3, 500.0) == 1500.0


def test_loaded_silent_cost():
    total = loaded_silent_cost_usd(
        token_cost_silent=1.0,
        detection_hours_silent=2.0,
        hourly_rate=80.0,
        silent_count=3,
        incident_usd=500.0,
    )
    assert total == 1.0 + 160.0 + 1500.0


def test_wilson_interval_bounds():
    ci = wilson_interval(5, 10)
    assert ci is not None
    assert 0.0 <= ci[0] <= ci[1] <= 1.0