import csv
from pathlib import Path

from analyze_util import summarize_runs
from baseline_util import load_baseline
from format_util import ci_text, markdown_table, pass_mix, pct, usd
from models import BaselineGroup, CascadeSummary, ExperimentConfig, RunRecord


def write_reports(
    out_dir: Path,
    runs: list[RunRecord],
    config: ExperimentConfig,
    baseline_path: Path,
    dry_run: bool,
) -> CascadeSummary:
    summary = summarize_runs(runs)
    task_ids = {run.task_id for run in runs}
    baseline = load_baseline(baseline_path, task_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_summary_markdown(summary, runs, config, baseline, baseline_path, dry_run)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")
    _write_csv(out_dir / "summary.csv", summary, runs)
    return summary


def render_summary_markdown(
    summary: CascadeSummary,
    runs: list[RunRecord],
    config: ExperimentConfig,
    baseline: list[BaselineGroup] | None,
    baseline_path: Path,
    dry_run: bool,
) -> str:
    mode = "dry-run / mock (not live API data)" if dry_run else "live API"
    model_line = ", ".join(f"{model.key} ({model.model_id})" for model in config.models)
    parts = [
        "# Budget-first cascade",
        "",
        f"- Mode: **{mode}**",
        f"- Trials: **{summary.n}** ({summary.verified} verified)",
        f"- Models: {model_line}",
        "",
        "## Headline",
        "",
        _headline_table(summary),
        "",
        "## Per task",
        "",
        _task_table(summary),
        "",
        "## Per run",
        "",
        _run_table(runs),
        "",
        "## Comparison",
        "",
        _comparison_section(summary, baseline, baseline_path, dry_run),
        "",
        "## Formulas",
        "",
        "- Token cost of a call: `(input_tokens / 1e6) * that model's input price + (output_tokens / 1e6) * output price`",
        "- Trial cost: sum of solve and summary calls, each priced on the tier that made the call",
        "- Success rate: `verified / n`",
        "- Token CPVS: `total token $ / verified` (`n/a` when verified is 0)",
        "- Retries: escalations before stop (0 budget, 1 cheap, 2 frontier)",
        "- Residual silent: final outcome is still a verifier rejection",
        "- Caught silent: an earlier tier was silently wrong and a later tier passed",
        "",
    ]
    return "\n".join(parts)


def _headline_table(summary: CascadeSummary) -> str:
    headers = [
        "Trials",
        "Verified",
        "Success rate",
        "95% CI",
        "Input tokens",
        "Output tokens",
        "Total token $",
        "Token CPVS",
        "Mean retries",
        "Passing mix",
        "Residual silent",
        "Caught silent",
    ]
    row = [
        str(summary.n),
        str(summary.verified),
        pct(summary.success_rate),
        ci_text(summary.success_rate_ci),
        str(summary.input_tokens),
        str(summary.output_tokens),
        usd(summary.total_token_cost_usd),
        usd(summary.token_cpvs),
        f"{summary.mean_retries:.2f}",
        pass_mix(summary.passed_by),
        str(summary.residual_silent),
        str(summary.caught_silent),
    ]
    return markdown_table(headers, [row])


def _task_table(summary: CascadeSummary) -> str:
    headers = [
        "Task",
        "N",
        "Verified",
        "Success rate",
        "Input tokens",
        "Output tokens",
        "Total $",
        "Mean retries",
        "Passing mix",
    ]
    rows = [_task_row(task) for task in summary.by_task]
    return markdown_table(headers, rows)


def _task_row(task) -> list[str]:
    return [
        task.task_id,
        str(task.n),
        str(task.verified),
        pct(task.success_rate),
        str(task.input_tokens),
        str(task.output_tokens),
        usd(task.total_token_cost_usd),
        f"{task.mean_retries:.2f}",
        pass_mix(task.passed_by),
    ]


def _run_table(runs: list[RunRecord]) -> str:
    headers = [
        "Run",
        "Task",
        "Trial",
        "Input tokens",
        "Output tokens",
        "Cost",
        "Success",
        "Passing model",
        "Retries",
        "Outcome",
    ]
    rows = [
        [
            run.run_id,
            run.task_id,
            str(run.trial_index),
            str(run.input_tokens),
            str(run.output_tokens),
            usd(run.token_cost_usd),
            "yes" if run.verified else "no",
            run.passing_model or "none",
            str(run.retries),
            run.outcome,
        ]
        for run in runs
    ]
    return markdown_table(headers, rows)


def _comparison_section(
    summary: CascadeSummary,
    baseline: list[BaselineGroup] | None,
    baseline_path: Path,
    dry_run: bool,
) -> str:
    body = _comparison_body(summary, baseline, baseline_path)
    if not dry_run:
        return body
    note = (
        "Dry-run cascade tokens are mock estimates. Independent rows are the live "
        "cost log, so this table is not a measurement."
    )
    return f"{body}\n\n{note}"


def _comparison_body(
    summary: CascadeSummary,
    baseline: list[BaselineGroup] | None,
    baseline_path: Path,
) -> str:
    caveat = (
        "Experiment 1's frontier cost includes up to two same-model retries; "
        "this cascade never retries a tier."
    )
    if baseline is None:
        return f"Baseline log not found: `{baseline_path}`\n\n{caveat}"
    headers = [
        "Strategy",
        "N",
        "Success rate",
        "Input tokens",
        "Output tokens",
        "Total token $",
        "Token CPVS",
    ]
    rows = [_strategy_row("cascade", summary.n, summary.success_rate, summary)]
    rows.extend(_baseline_row(group) for group in baseline)
    return markdown_table(headers, rows) + "\n\n" + caveat


def _strategy_row(name: str, n: int, rate: float, summary: CascadeSummary) -> list[str]:
    return [
        name,
        str(n),
        pct(rate),
        str(summary.input_tokens),
        str(summary.output_tokens),
        usd(summary.total_token_cost_usd),
        usd(summary.token_cpvs),
    ]


def _baseline_row(group: BaselineGroup) -> list[str]:
    return [
        f"{group.name} only (independent)",
        str(group.n),
        pct(group.success_rate),
        str(group.input_tokens),
        str(group.output_tokens),
        usd(group.total_token_cost_usd),
        usd(group.token_cpvs),
    ]


def _write_csv(path: Path, summary: CascadeSummary, runs: list[RunRecord]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "kind",
                "name",
                "n",
                "verified",
                "success_rate",
                "input_tokens",
                "output_tokens",
                "total_token_cost_usd",
                "mean_retries",
                "passing_model",
                "retries",
                "outcome",
                "passing_mix",
            ]
        )
        for task in summary.by_task:
            writer.writerow(_csv_task(task))
        for run in runs:
            writer.writerow(_csv_run(run))


def _csv_task(task) -> list[object]:
    return [
        "task",
        task.task_id,
        task.n,
        task.verified,
        f"{task.success_rate:.6f}",
        task.input_tokens,
        task.output_tokens,
        f"{task.total_token_cost_usd:.8f}",
        f"{task.mean_retries:.4f}",
        "",
        "",
        "",
        pass_mix(task.passed_by),
    ]


def _csv_run(run: RunRecord) -> list[object]:
    return [
        "run",
        run.task_id,
        1,
        int(run.verified),
        "1.000000" if run.verified else "0.000000",
        run.input_tokens,
        run.output_tokens,
        f"{run.token_cost_usd:.8f}",
        f"{float(run.retries):.4f}",
        run.passing_model or "none",
        run.retries,
        run.outcome,
        "",
    ]
