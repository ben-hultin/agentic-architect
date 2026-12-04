from models import RunRecord
from analyze_util import (
    sensitivity_rows,
    summarize_group,
    summarize_runs,
)


def _run(**overrides) -> RunRecord:
    base = dict(
        run_id="r1",
        task_id="parse_invoice_total",
        model_key="cheap",
        model_id="gpt-4o-mini",
        trial_index=0,
        retries=0,
        input_tokens=1000,
        output_tokens=100,
        token_cost_usd=0.01,
        verified=True,
        human_fix_minutes=0.0,
        latency_ms=100,
        error=None,
        output_excerpt="ok",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    base.update(overrides)
    return RunRecord(**base)


def test_summarize_group_includes_failures_in_cpvs():
    runs = [
        _run(run_id="a", verified=True, token_cost_usd=0.02, human_fix_minutes=0),
        _run(run_id="b", verified=False, token_cost_usd=0.03, human_fix_minutes=30),
    ]
    summary = summarize_group("cheap", runs, hourly_rate=60.0)
    assert summary.n == 2
    assert summary.verified == 1
    assert summary.success_rate == 0.5
    assert abs(summary.total_token_cost_usd - 0.05) < 1e-12
    assert abs(summary.total_human_cost_usd - 30.0) < 1e-12
    assert abs(summary.token_cpvs - 0.05) < 1e-12
    assert abs(summary.loaded_cpvs - 30.05) < 1e-12
    assert summary.mean_human_minutes_on_failures == 30.0


def test_summarize_group_zero_successes_has_none_cpvs():
    runs = [_run(verified=False, token_cost_usd=1.0, human_fix_minutes=10)]
    summary = summarize_group("cheap", runs, hourly_rate=60.0)
    assert summary.token_cpvs is None
    assert summary.loaded_cpvs is None
    assert summary.success_rate == 0.0


def test_summarize_runs_splits_by_model_and_task():
    runs = [
        _run(run_id="c0", model_key="cheap", task_id="t1", verified=True, token_cost_usd=0.01),
        _run(run_id="c1", model_key="cheap", task_id="t2", verified=False, token_cost_usd=0.02, human_fix_minutes=6),
        _run(run_id="f0", model_key="frontier", task_id="t1", verified=True, token_cost_usd=0.10),
        _run(run_id="f1", model_key="frontier", task_id="t2", verified=True, token_cost_usd=0.20),
    ]
    analysis = summarize_runs(runs, hourly_rate=80.0)
    by_model = {row.name: row for row in analysis.by_model}
    assert by_model["cheap"].verified == 1
    assert by_model["frontier"].verified == 2
    assert by_model["frontier"].success_rate == 1.0
    by_task = {row.name: row for row in analysis.by_task}
    assert by_task["t1"].verified == 2
    assert by_task["t2"].verified == 1


def test_sensitivity_rows_recompute_loaded_cpvs_at_each_rate():
    runs = [
        _run(run_id="ok", verified=True, token_cost_usd=0.05, human_fix_minutes=0),
        _run(run_id="bad", verified=False, token_cost_usd=0.05, human_fix_minutes=60),
    ]
    rows = sensitivity_rows(runs, rates=(50.0, 100.0))
    cheap_50 = next(row for row in rows if row.hourly_rate == 50.0)
    cheap_100 = next(row for row in rows if row.hourly_rate == 100.0)
    # 60 minutes of human time: $50 vs $100, plus $0.10 tokens, one success
    assert abs(cheap_50.loaded_cpvs - 50.10) < 1e-12
    assert abs(cheap_100.loaded_cpvs - 100.10) < 1e-12
