from collections import defaultdict

from cost_util import (
    cost_per_verified_success,
    fully_loaded_cost_usd,
    human_cost_usd,
    sample_stdev,
    success_rate,
    wilson_interval,
)
from models import Analysis, GroupSummary, RunRecord, SensitivityRow


def summarize_group(name: str, runs: list[RunRecord], hourly_rate: float) -> GroupSummary:
    n = len(runs)
    verified = sum(1 for run in runs if run.verified)
    token_costs = [run.token_cost_usd for run in runs]
    total_token_cost = sum(token_costs)
    total_human_cost = sum(human_cost_usd(run.human_fix_minutes, hourly_rate) for run in runs)
    failures = [run.human_fix_minutes for run in runs if not run.verified]
    return GroupSummary(
        name=name,
        n=n,
        verified=verified,
        success_rate=success_rate(verified, n),
        success_rate_ci=wilson_interval(verified, n),
        total_token_cost_usd=total_token_cost,
        total_human_cost_usd=total_human_cost,
        token_cpvs=cost_per_verified_success(total_token_cost, verified),
        loaded_cpvs=cost_per_verified_success(total_token_cost + total_human_cost, verified),
        mean_token_cost_usd=(total_token_cost / n) if n else 0.0,
        stdev_token_cost_usd=sample_stdev(token_costs),
        mean_retries=(sum(run.retries for run in runs) / n) if n else 0.0,
        mean_human_minutes=(sum(run.human_fix_minutes for run in runs) / n) if n else 0.0,
        mean_human_minutes_on_failures=(sum(failures) / len(failures)) if failures else None,
    )


def summarize_runs(runs: list[RunRecord], hourly_rate: float) -> Analysis:
    by_model: dict[str, list[RunRecord]] = defaultdict(list)
    by_task: dict[str, list[RunRecord]] = defaultdict(list)
    by_model_task: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        by_model[run.model_key].append(run)
        by_task[run.task_id].append(run)
        by_model_task[f"{run.model_key}/{run.task_id}"].append(run)
    return Analysis(
        overall=summarize_group("overall", runs, hourly_rate),
        by_model=tuple(summarize_group(name, group, hourly_rate) for name, group in sorted(by_model.items())),
        by_task=tuple(summarize_group(name, group, hourly_rate) for name, group in sorted(by_task.items())),
        by_model_task=tuple(
            summarize_group(name, group, hourly_rate) for name, group in sorted(by_model_task.items())
        ),
        hourly_rate=hourly_rate,
    )


def sensitivity_rows(runs: list[RunRecord], rates: tuple[float, ...]) -> tuple[SensitivityRow, ...]:
    by_model: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        by_model[run.model_key].append(run)
    rows: list[SensitivityRow] = []
    for model_key, group in sorted(by_model.items()):
        for rate in rates:
            summary = summarize_group(model_key, group, rate)
            rows.append(
                SensitivityRow(
                    model_key=model_key,
                    hourly_rate=rate,
                    loaded_cpvs=summary.loaded_cpvs,
                )
            )
    return tuple(rows)


def loaded_cost_for_run(run: RunRecord, hourly_rate: float) -> float:
    return fully_loaded_cost_usd(run.token_cost_usd, run.human_fix_minutes, hourly_rate)
