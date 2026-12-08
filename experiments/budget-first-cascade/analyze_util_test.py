from analyze_util import summarize_runs
from models import RunRecord


def test_per_task_totals_count_passing_model_and_retries():
    runs = [
        _run("alpha", True, "budget", 0, 100, 10, 0.01, "true_success", False),
        _run("alpha", True, "cheap", 1, 200, 20, 0.02, "true_success", True),
        _run("alpha", False, None, 2, 300, 30, 0.03, "silent_failure", False),
        _run("beta", True, "frontier", 2, 50, 5, 0.04, "true_success", False),
    ]
    summary = summarize_runs(runs)
    assert summary.n == 4
    assert summary.verified == 3
    assert summary.input_tokens == 650
    assert summary.output_tokens == 65
    assert summary.total_token_cost_usd == 0.10
    assert summary.passed_by == {"budget": 1, "cheap": 1, "frontier": 1, "none": 1}
    assert summary.residual_silent == 1
    assert summary.caught_silent == 1
    alpha = summary.by_task[0]
    assert alpha.task_id == "alpha"
    assert alpha.n == 3
    assert alpha.verified == 2
    assert alpha.input_tokens == 600
    assert alpha.output_tokens == 60
    assert alpha.total_token_cost_usd == 0.06
    assert alpha.mean_retries == 1.0
    assert alpha.passed_by["budget"] == 1
    assert alpha.passed_by["cheap"] == 1
    assert alpha.passed_by["none"] == 1


def _run(
    task_id: str,
    verified: bool,
    passing_model: str | None,
    retries: int,
    input_tokens: int,
    output_tokens: int,
    cost: float,
    outcome: str,
    caught_silent: bool,
) -> RunRecord:
    return RunRecord(
        run_id="r",
        task_id=task_id,
        trial_index=0,
        retries=retries,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        token_cost_usd=cost,
        verified=verified,
        passing_model=passing_model,
        outcome=outcome,
        caught_silent=caught_silent,
        latency_ms=1,
        error=None,
        output_excerpt="",
        timestamp="t",
        attempts=(),
    )
