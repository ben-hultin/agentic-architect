from pathlib import Path

from analyze_util import sensitivity_rows, summarize_runs
from models import Analysis, ExperimentConfig, GroupSummary, RunRecord


def usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1:
        return f"${value:.2f}"
    formatted = f"${value:.4f}"
    if formatted in {"$0.0000", "$-0.0000"} and value != 0:
        return f"${value:.6f}"
    return formatted


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def hours_text(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f}"


def ci_text(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"{pct(ci[0])}–{pct(ci[1])}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _model_rows(analysis: Analysis) -> list[list[str]]:
    rows = []
    for row in analysis.by_model:
        rows.append(
            [
                row.name,
                str(row.n),
                str(row.true_success),
                str(row.silent),
                pct(row.true_success_rate),
                ci_text(row.true_success_rate_ci),
                pct(row.silent_failure_rate),
                ci_text(row.silent_failure_rate_ci),
                pct(row.conditional_silent_rate) if row.conditional_silent_rate is not None else "n/a",
                pct(row.dashboard_gap),
                usd(row.loaded_silent_cost_usd),
            ]
        )
    return rows


def render_summary_markdown(
    analysis: Analysis,
    config: ExperimentConfig,
    runs: list[RunRecord],
    dry_run: bool,
) -> str:
    overall = analysis.overall
    sensitivity = sensitivity_rows(
        runs,
        config.sensitivity_rates_usd,
        config.sensitivity_incident_usd,
    )
    model_keys = sorted({row.model_key for row in sensitivity})
    rate_headers = ["Model"] + [
        f"${rate:.0f}/hr @ ${incident:.0f}/inc"
        for rate in config.sensitivity_rates_usd
        for incident in config.sensitivity_incident_usd
    ]
    sensitivity_table_rows = []
    for model_key in model_keys:
        cells = [model_key]
        for rate in config.sensitivity_rates_usd:
            for incident in config.sensitivity_incident_usd:
                match = next(
                    row
                    for row in sensitivity
                    if row.model_key == model_key
                    and row.hourly_rate == rate
                    and row.silent_incident_usd == incident
                )
                cells.append(usd(match.loaded_silent_cost_usd))
        sensitivity_table_rows.append(cells)

    task_rows = [
        [
            row.name,
            str(row.n),
            str(row.silent),
            pct(row.silent_failure_rate),
            pct(row.dashboard_gap),
        ]
        for row in analysis.by_task
    ]
    mode = "dry-run / mock (not live API data)" if dry_run else "live API"
    return "\n".join(
        [
            "# Silent failures in scheduled agents",
            "",
            f"- Mode: **{mode}**",
            f"- Runs: **{overall.n}** ({overall.true_success} true success, {overall.silent} silent)",
            f"- Human hourly rate: **${analysis.hourly_rate:.0f}**",
            f"- Silent incident cost: **${analysis.silent_incident_usd:.0f}**",
            f"- Models: {', '.join(model.key + ' (' + model.model_id + ')' for model in config.models)}",
            "",
            "## Headline",
            "",
            markdown_table(
                [
                    "Model",
                    "N",
                    "True OK",
                    "Silent",
                    "True success rate",
                    "95% CI",
                    "Silent failure rate",
                    "95% CI",
                    "Silent | claimed OK",
                    "Dashboard gap",
                    "Loaded silent cost",
                ],
                _model_rows(analysis),
            ),
            "",
            "## Sensitivity",
            "",
            "Fully-loaded silent failure cost (silent token spend + detection time + incident allowance).",
            "",
            markdown_table(rate_headers, sensitivity_table_rows),
            "",
            "## Per-task",
            "",
            markdown_table(
                ["Task", "N", "Silent", "Silent rate", "Dashboard gap"],
                task_rows,
            ),
            "",
            "## Formulas",
            "",
            "- True success rate: `true_success / n`",
            "- Silent failure rate: `silent / n` (headline)",
            "- Conditional silent rate: `silent / (true_success + silent)` among claimed OK",
            "- Dashboard gap: `(claimed_ok / n) - (true_success / n)`",
            "- Loaded silent cost: `sum(token on silent) + sum(detection_hours * hourly_rate) + silent_count * incident_usd`",
            "- Confidence intervals use the Wilson score interval at 95%.",
            "",
        ]
    )


def write_summary_csv(path: Path, analysis: Analysis) -> None:
    headers = [
        "group",
        "name",
        "n",
        "true_success",
        "silent",
        "loud",
        "false_alarm",
        "true_success_rate",
        "silent_failure_rate",
        "conditional_silent_rate",
        "dashboard_gap",
        "loaded_silent_cost_usd",
        "mean_token_cost_usd",
        "mean_detection_hours",
        "mean_detection_hours_on_silent",
    ]
    lines = [",".join(headers)]

    def emit(group: str, row: GroupSummary) -> None:
        values = [
            group,
            row.name,
            str(row.n),
            str(row.true_success),
            str(row.silent),
            str(row.loud),
            str(row.false_alarm),
            f"{row.true_success_rate:.6f}",
            f"{row.silent_failure_rate:.6f}",
            "" if row.conditional_silent_rate is None else f"{row.conditional_silent_rate:.6f}",
            f"{row.dashboard_gap:.6f}",
            f"{row.loaded_silent_cost_usd:.8f}",
            f"{row.mean_token_cost_usd:.8f}",
            f"{row.mean_detection_hours:.4f}",
            "" if row.mean_detection_hours_on_silent is None else f"{row.mean_detection_hours_on_silent:.4f}",
        ]
        lines.append(",".join(values))

    emit("overall", analysis.overall)
    for row in analysis.by_model:
        emit("model", row)
    for row in analysis.by_task:
        emit("task", row)
    for row in analysis.by_model_task:
        emit("model_task", row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_silent_rate_svg(path: Path, analysis: Analysis) -> None:
    rows = list(analysis.by_model)
    width = 720
    left = 160
    bar_h = 28
    gap = 36
    top = 80
    height = max(280, top + len(rows) * (bar_h + gap) + 40)
    max_val = max((row.silent_failure_rate for row in rows), default=0.0) or 0.01
    usable = width - left - 80
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0b0f14"/>',
        '<text x="24" y="32" fill="#e8edf2" font-size="18" font-family="sans-serif">Silent failure rate by model</text>',
        '<text x="24" y="52" fill="#8b98a5" font-size="12" font-family="sans-serif">Jobs that returned ok but left the world wrong</text>',
    ]
    colors = ["#f0b429", "#6ea8fe", "#3dd68c"]
    for index, row in enumerate(rows):
        y = top + index * (bar_h + gap)
        value = row.silent_failure_rate
        bar_w = max(4.0, (value / max_val) * usable)
        color = colors[index % len(colors)]
        parts.append(
            f'<text x="24" y="{y + 20}" fill="#e8edf2" font-size="14" font-family="sans-serif">{row.name}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="6" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{left + bar_w + 10:.1f}" y="{y + 20}" fill="#e8edf2" font-size="14" font-family="sans-serif">{pct(value)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_analysis_outputs(
    out_dir: Path,
    runs: list[RunRecord],
    config: ExperimentConfig,
    hourly_rate: float | None = None,
    incident_usd: float | None = None,
    dry_run: bool = False,
) -> Analysis:
    rate = hourly_rate if hourly_rate is not None else config.human_hourly_rate_usd
    incident = incident_usd if incident_usd is not None else config.silent_incident_usd
    analysis = summarize_runs(runs, rate, incident)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(
        render_summary_markdown(analysis, config, runs, dry_run),
        encoding="utf-8",
    )
    write_summary_csv(out_dir / "summary.csv", analysis)
    write_silent_rate_svg(out_dir / "silent_rate.svg", analysis)
    return analysis