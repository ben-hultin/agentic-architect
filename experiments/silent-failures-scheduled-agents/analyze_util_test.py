from analyze_util import summarize_group, summarize_runs
from models import RunRecord


def _run(outcome: str, token: float = 0.01, detection: float = 0.0) -> RunRecord:
    claimed = outcome in {"true_success", "silent_failure"}
    world_ok = outcome == "true_success"
    return RunRecord(
        run_id="r",
        task_id="invoice_ingest_after_credit",
        model_key="cheap",
        model_id="m",
        trial_index=0,
        retries=0,
        input_tokens=100,
        output_tokens=50,
        token_cost_usd=token,
        outcome=outcome,
        claimed_ok=claimed,
        world_ok=world_ok,
        detection_hours=detection,
        latency_ms=1,
        error=None,
        output_excerpt="",
        timestamp="2026-01-01T00:00:00+00:00",
    )


def test_summarize_hard_shaped_mix():
    runs = [
        _run("true_success"),
        _run("true_success"),
        _run("silent_failure", detection=4.0),
        _run("loud_failure"),
    ]
    summary = summarize_group("g", runs, hourly_rate=80.0, incident_usd=500.0)
    assert summary.n == 4
    assert summary.true_success == 2
    assert summary.silent == 1
    assert summary.silent_failure_rate == 0.25
    assert summary.conditional_silent_rate == 1 / 3
    assert abs(summary.dashboard_gap - 0.25) < 1e-9


def test_summarize_runs_groups():
    runs = [_run("true_success"), _run("silent_failure", detection=2.0)]
    analysis = summarize_runs(runs, hourly_rate=80.0, incident_usd=500.0)
    assert analysis.overall.n == 2
    assert len(analysis.by_model) == 1