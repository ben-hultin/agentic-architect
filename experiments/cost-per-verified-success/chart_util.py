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


def minutes_text(value: float | None) -> str:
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


def _total_loaded_cost_usd(row: GroupSummary) -> float:
    return row.total_token_cost_usd + row.total_human_cost_usd


def _model_rows(analysis: Analysis) -> list[list[str]]:
    rows = []
    for row in analysis.by_model:
        rows.append(
            [
                row.name,
                str(row.n),
                str(row.verified),
                pct(row.success_rate),
                ci_text(row.success_rate_ci),
                usd(row.token_cpvs),
                usd(row.loaded_cpvs),
                usd(row.total_token_cost_usd),
                usd(row.total_human_cost_usd),
                usd(_total_loaded_cost_usd(row)),
                usd(row.mean_token_cost_usd),
                usd(row.stdev_token_cost_usd),
                f"{row.mean_retries:.2f}",
                minutes_text(row.mean_human_minutes_on_failures),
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
    rates = config.sensitivity_rates_usd
    sensitivity = sensitivity_rows(runs, rates)
    rate_headers = ["Model"] + [f"${rate:.0f}/hr" for rate in rates]
    model_keys = sorted({row.model_key for row in sensitivity})
    sensitivity_table_rows = []
    for model_key in model_keys:
        cells = [model_key]
        for rate in rates:
            match = next(
                row for row in sensitivity if row.model_key == model_key and row.hourly_rate == rate
            )
            cells.append(usd(match.loaded_cpvs))
        sensitivity_table_rows.append(cells)

    task_rows = [
        [
            row.name,
            str(row.n),
            str(row.verified),
            pct(row.success_rate),
            usd(row.token_cpvs),
            usd(row.loaded_cpvs),
        ]
        for row in analysis.by_task
    ]
    model_task_rows = [
        [
            row.name,
            str(row.verified) + "/" + str(row.n),
            pct(row.success_rate),
            usd(row.token_cpvs),
            usd(row.loaded_cpvs),
        ]
        for row in analysis.by_model_task
    ]
    mode = "dry-run / mock (not live API data)" if dry_run else "live API"
    return "\n".join(
        [
            "# Cost per verified success",
            "",
            f"- Mode: **{mode}**",
            f"- Runs: **{overall.n}** ({overall.verified} verified)",
            f"- Human hourly rate: **${analysis.hourly_rate:.0f}**",
            f"- Models: {', '.join(model.key + ' (' + model.model_id + ')' for model in config.models)}",
            "",
            "## Headline",
            "",
            markdown_table(
                [
                    "Model",
                    "N",
                    "Verified",
                    "Success rate",
                    "95% CI",
                    "Token CPVS",
                    "Fully-loaded CPVS",
                    "Total token $",
                    "Total human $",
                    "Total cost $",
                    "Mean token $",
                    "Stdev token $",
                    "Mean retries",
                    "Mean fix min (failures)",
                ],
                _model_rows(analysis),
            ),
            "",
            "## Sensitivity to human hourly rate",
            "",
            "Fully-loaded cost per verified success at different values of knowledge-worker time.",
            "",
            markdown_table(rate_headers, sensitivity_table_rows),
            "",
            "## Per-task",
            "",
            markdown_table(
                ["Task", "N", "Verified", "Success rate", "Token CPVS", "Fully-loaded CPVS"],
                task_rows,
            ),
            "",
            "## Per model × task",
            "",
            markdown_table(
                ["Model/task", "Verified", "Success rate", "Token CPVS", "Fully-loaded CPVS"],
                model_task_rows,
            ),
            "",
            "## Formulas",
            "",
            "- Token cost of a run: `c_i = (input_tokens_i / 1e6) * p_in + (output_tokens_i / 1e6) * p_out`",
            "- Human cost of a run: `h_i = (fix_minutes_i / 60) * hourly_rate`",
            "- Total token spend (per model): `sum(c_i)` over all runs",
            "- Total human spend (per model): `sum(h_i)` at the headline hourly rate",
            "- Total cost (per model): `sum(c_i + h_i)`",
            "- Cost per verified success (tokens only): `sum(c_i) / sum(v_i)`",
            "- Fully-loaded CPVS: `sum(c_i + h_i) / sum(v_i)`",
            "- Failed runs stay in the numerator. If `sum(v_i) = 0`, CPVS is `n/a`.",
            "- Success-rate confidence intervals use the Wilson score interval at 95%.",
            "",
        ]
    )


def write_summary_csv(path: Path, analysis: Analysis) -> None:
    headers = [
        "group",
        "name",
        "n",
        "verified",
        "success_rate",
        "token_cpvs",
        "loaded_cpvs",
        "total_token_cost_usd",
        "total_human_cost_usd",
        "mean_token_cost_usd",
        "stdev_token_cost_usd",
        "mean_retries",
        "mean_human_minutes",
        "mean_human_minutes_on_failures",
    ]
    lines = [",".join(headers)]

    def emit(group: str, row: GroupSummary) -> None:
        values = [
            group,
            row.name,
            str(row.n),
            str(row.verified),
            f"{row.success_rate:.6f}",
            "" if row.token_cpvs is None else f"{row.token_cpvs:.8f}",
            "" if row.loaded_cpvs is None else f"{row.loaded_cpvs:.8f}",
            f"{row.total_token_cost_usd:.8f}",
            f"{row.total_human_cost_usd:.8f}",
            f"{row.mean_token_cost_usd:.8f}",
            "" if row.stdev_token_cost_usd is None else f"{row.stdev_token_cost_usd:.8f}",
            f"{row.mean_retries:.4f}",
            f"{row.mean_human_minutes:.4f}",
            "" if row.mean_human_minutes_on_failures is None else f"{row.mean_human_minutes_on_failures:.4f}",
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


def write_cpvs_svg(path: Path, analysis: Analysis) -> None:
    rows = list(analysis.by_model)
    width = 720
    left = 160
    bar_h = 28
    gap = 36
    top = 80
    height = max(280, top + len(rows) * (bar_h + gap) + 24)
    max_val = max((row.loaded_cpvs or 0.0) for row in rows) or 1.0
    usable = width - left - 80
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0b0f14"/>',
        '<text x="24" y="32" fill="#e8edf2" font-size="18" font-family="sans-serif">Fully-loaded cost per verified success</text>',
        '<text x="24" y="52" fill="#8b98a5" font-size="12" font-family="sans-serif">Includes failed runs and human fix time</text>',
    ]
    colors = ["#6ea8fe", "#f0b429", "#3dd68c"]
    for index, row in enumerate(rows):
        y = top + index * (bar_h + gap)
        value = row.loaded_cpvs or 0.0
        bar_w = max(4.0, (value / max_val) * usable)
        color = colors[index % len(colors)]
        parts.append(
            f'<text x="24" y="{y + 20}" fill="#e8edf2" font-size="14" font-family="sans-serif">{row.name}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="6" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{left + bar_w + 10:.1f}" y="{y + 20}" fill="#e8edf2" font-size="14" font-family="sans-serif">{usd(row.loaded_cpvs)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_analysis_outputs(
    out_dir: Path,
    runs: list[RunRecord],
    config: ExperimentConfig,
    hourly_rate: float,
    dry_run: bool,
) -> Analysis:
    analysis = summarize_runs(runs, hourly_rate)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(
        render_summary_markdown(analysis, config, runs, dry_run),
        encoding="utf-8",
    )
    write_summary_csv(out_dir / "summary.csv", analysis)
    write_cpvs_svg(out_dir / "cpvs.svg", analysis)
    return analysis
