from analyze_util import summarize_runs
from chart_util import markdown_table, render_summary_markdown, usd, write_analysis_outputs
from models import ExperimentConfig, ModelConfig, RunRecord


def _run(model_key: str, verified: bool, token_cost: float, minutes: float) -> RunRecord:
    return RunRecord(
        run_id=model_key + ("ok" if verified else "bad"),
        task_id="t1",
        model_key=model_key,
        model_id=model_key,
        trial_index=0,
        retries=0,
        input_tokens=10,
        output_tokens=5,
        token_cost_usd=token_cost,
        verified=verified,
        human_fix_minutes=minutes,
        latency_ms=1,
        error=None,
        output_excerpt="x",
        timestamp="2026-01-01T00:00:00+00:00",
    )


def test_usd_and_markdown_table_formatting():
    assert usd(None) == "n/a"
    assert usd(0.0012) == "$0.0012"
    assert usd(12.3) == "$12.30"
    assert usd(0.00002) == "$0.000020"
    table = markdown_table(["A", "B"], [["1", "2"]])
    assert table.splitlines()[0] == "| A | B |"


def test_write_analysis_outputs_creates_summary_files(tmp_path):
    runs = [
        _run("cheap", True, 0.01, 0),
        _run("cheap", False, 0.02, 30),
        _run("frontier", True, 0.10, 0),
    ]
    config = ExperimentConfig(
        runs_per_task=1,
        max_retries=0,
        temperature=0.3,
        human_hourly_rate_usd=80.0,
        sensitivity_rates_usd=(50.0, 80.0),
        output_dir=str(tmp_path),
        models=(
            ModelConfig("cheap", "mini", "mock", 1, 2, 0.4),
            ModelConfig("frontier", "full", "mock", 1, 2, 0.8),
        ),
    )
    analysis = write_analysis_outputs(tmp_path, runs, config, hourly_rate=80.0, dry_run=True)
    assert analysis.overall.n == 3
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Fully-loaded CPVS" in summary
    assert "Total token $" in summary
    assert "Total cost $" in summary
    assert "dry-run" in summary
    assert "Mean fix min (failures)" in summary
    assert "30.0" in summary
    csv_text = (tmp_path / "summary.csv").read_text(encoding="utf-8")
    assert "mean_human_minutes_on_failures" in csv_text
    assert "model_task" in csv_text
    assert "cheap/t1" in csv_text
    assert "<svg" in (tmp_path / "cpvs.svg").read_text(encoding="utf-8")
    rendered = render_summary_markdown(summarize_runs(runs, 80.0), config, runs, True)
    assert "parse_invoice_total" not in rendered or "t1" in rendered
