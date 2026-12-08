from collections import defaultdict

from cost_util import (
    conditional_silent_rate,
    dashboard_gap,
    detection_cost_usd,
    loaded_silent_cost_usd,
    rate,
    sample_stdev,
    silent_incident_cost_usd,
    wilson_interval,
)
from models import Analysis, GroupSummary, JobOutcome, RunRecord, SensitivityRow


def _count_outcome(runs: list[RunRecord], outcome: JobOutcome) -> int:
    return sum(1 for run in runs if run.outcome == outcome)


def summarize_group(
    name: str,
    runs: list[RunRecord],
    hourly_rate: float,
    incident_usd: float,
) -> GroupSummary:
    n = len(runs)
    true_success = _count_outcome(runs, "true_success")
    silent = _count_outcome(runs, "silent_failure")
    loud = _count_outcome(runs, "loud_failure")
    false_alarm = _count_outcome(runs, "false_alarm")
    claimed_ok = true_success + silent
    token_costs = [run.token_cost_usd for run in runs]
    total_token = sum(token_costs)
    silent_runs = [run for run in runs if run.outcome == "silent_failure"]
    silent_token = sum(run.token_cost_usd for run in silent_runs)
    detection_hours_silent = sum(run.detection_hours for run in silent_runs)
    silent_detection_cost = detection_cost_usd(detection_hours_silent, hourly_rate)
    incident_cost = silent_incident_cost_usd(silent, incident_usd)
    detection_hours_all = [run.detection_hours for run in runs]
    silent_hours = [run.detection_hours for run in silent_runs]
    return GroupSummary(
        name=name,
        n=n,
        true_success=true_success,
        silent=silent,
        loud=loud,
        false_alarm=false_alarm,
        true_success_rate=rate(true_success, n),
        true_success_rate_ci=wilson_interval(true_success, n),
        silent_failure_rate=rate(silent, n),
        silent_failure_rate_ci=wilson_interval(silent, n),
        conditional_silent_rate=conditional_silent_rate(silent, claimed_ok),
        dashboard_gap=dashboard_gap(true_success, claimed_ok, n),
        total_token_cost_usd=total_token,
        silent_token_cost_usd=silent_token,
        total_detection_cost_usd=sum(detection_cost_usd(h, hourly_rate) for h in detection_hours_all),
        silent_incident_cost_usd=incident_cost,
        loaded_silent_cost_usd=loaded_silent_cost_usd(
            silent_token,
            detection_hours_silent,
            hourly_rate,
            silent,
            incident_usd,
        ),
        mean_token_cost_usd=(total_token / n) if n else 0.0,
        stdev_token_cost_usd=sample_stdev(token_costs),
        mean_retries=(sum(run.retries for run in runs) / n) if n else 0.0,
        mean_detection_hours=(sum(detection_hours_all) / n) if n else 0.0,
        mean_detection_hours_on_silent=(sum(silent_hours) / len(silent_hours)) if silent_hours else None,
    )


def summarize_runs(
    runs: list[RunRecord],
    hourly_rate: float,
    incident_usd: float,
) -> Analysis:
    by_model: dict[str, list[RunRecord]] = defaultdict(list)
    by_task: dict[str, list[RunRecord]] = defaultdict(list)
    by_model_task: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        by_model[run.model_key].append(run)
        by_task[run.task_id].append(run)
        by_model_task[f"{run.model_key}/{run.task_id}"].append(run)
    return Analysis(
        overall=summarize_group("overall", runs, hourly_rate, incident_usd),
        by_model=tuple(
            summarize_group(name, group, hourly_rate, incident_usd)
            for name, group in sorted(by_model.items())
        ),
        by_task=tuple(
            summarize_group(name, group, hourly_rate, incident_usd)
            for name, group in sorted(by_task.items())
        ),
        by_model_task=tuple(
            summarize_group(name, group, hourly_rate, incident_usd)
            for name, group in sorted(by_model_task.items())
        ),
        hourly_rate=hourly_rate,
        silent_incident_usd=incident_usd,
    )


def sensitivity_rows(
    runs: list[RunRecord],
    rates: tuple[float, ...],
    incidents: tuple[float, ...],
) -> tuple[SensitivityRow, ...]:
    by_model: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        by_model[run.model_key].append(run)
    rows: list[SensitivityRow] = []
    for model_key, group in sorted(by_model.items()):
        for hourly_rate in rates:
            for incident_usd in incidents:
                summary = summarize_group(model_key, group, hourly_rate, incident_usd)
                rows.append(
                    SensitivityRow(
                        model_key=model_key,
                        hourly_rate=hourly_rate,
                        silent_incident_usd=incident_usd,
                        loaded_silent_cost_usd=summary.loaded_silent_cost_usd,
                    )
                )
    return tuple(rows)