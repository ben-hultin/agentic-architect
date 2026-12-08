from collections import Counter

from cost_util import cost_per_verified_success, success_rate, wilson_interval
from models import CascadeSummary, RunRecord, TaskSummary

PASS_ORDER = ("budget", "cheap", "frontier", "none")


def summarize_runs(runs: list[RunRecord]) -> CascadeSummary:
    verified = sum(1 for run in runs if run.verified)
    token_cost = sum(run.token_cost_usd for run in runs)
    n = len(runs)
    return CascadeSummary(
        n=n,
        verified=verified,
        success_rate=success_rate(verified, n),
        success_rate_ci=wilson_interval(verified, n),
        input_tokens=sum(run.input_tokens for run in runs),
        output_tokens=sum(run.output_tokens for run in runs),
        total_token_cost_usd=token_cost,
        token_cpvs=cost_per_verified_success(token_cost, verified),
        mean_retries=(sum(run.retries for run in runs) / n) if n else 0.0,
        passed_by=_pass_counts(runs),
        residual_silent=sum(1 for run in runs if run.outcome == "silent_failure"),
        caught_silent=sum(1 for run in runs if run.caught_silent),
        by_task=tuple(_task_summary(task_id, _for_task(runs, task_id)) for task_id in _task_ids(runs)),
    )


def _task_ids(runs: list[RunRecord]) -> list[str]:
    seen: list[str] = []
    for run in runs:
        if run.task_id not in seen:
            seen.append(run.task_id)
    return seen


def _for_task(runs: list[RunRecord], task_id: str) -> list[RunRecord]:
    return [run for run in runs if run.task_id == task_id]


def _task_summary(task_id: str, runs: list[RunRecord]) -> TaskSummary:
    verified = sum(1 for run in runs if run.verified)
    n = len(runs)
    return TaskSummary(
        task_id=task_id,
        n=n,
        verified=verified,
        success_rate=success_rate(verified, n),
        input_tokens=sum(run.input_tokens for run in runs),
        output_tokens=sum(run.output_tokens for run in runs),
        total_token_cost_usd=sum(run.token_cost_usd for run in runs),
        mean_retries=(sum(run.retries for run in runs) / n) if n else 0.0,
        passed_by=_pass_counts(runs),
    )


def _pass_counts(runs: list[RunRecord]) -> dict[str, int]:
    counts = Counter(run.passing_model or "none" for run in runs)
    return {key: int(counts.get(key, 0)) for key in PASS_ORDER}
