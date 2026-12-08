from pathlib import Path

from models import ExperimentConfig, ModelConfig
from report_util import write_reports
from runner_util import run_one
from runner_util_test import _config, _exact
from services.mock_llm_service import reset_capture


def test_summary_lists_task_cost_and_says_when_the_baseline_is_missing(tmp_path):
    reset_capture()
    config = _config((0.0, 1.0, 0.0))
    record = run_one(_exact(), 0, config, True)
    summary = write_reports(tmp_path, [record], config, tmp_path / "missing.jsonl", True)
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    csv_text = (tmp_path / "summary.csv").read_text(encoding="utf-8")
    assert "invoice" in text
    assert str(summary.input_tokens) in text
    assert str(summary.output_tokens) in text
    assert "cheap" in text
    assert "Baseline log not found:" in text
    assert "task,invoice" in csv_text
    assert "run,invoice" in csv_text


def test_summary_compares_with_a_baseline_log(tmp_path):
    reset_capture()
    config = _named_config(tmp_path)
    record = run_one(_exact(), 0, config, True)
    baseline = tmp_path / "baseline.jsonl"
    baseline.write_text(
        '{"model_key":"frontier","task_id":"invoice","verified":true,'
        '"input_tokens":10,"output_tokens":2,"token_cost_usd":0.5}\n',
        encoding="utf-8",
    )
    write_reports(tmp_path, [record], config, baseline, True)
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "frontier only (independent)" in text
    assert "same-model retries" in text
    assert "mock estimates" in text


def _named_config(tmp_path: Path) -> ExperimentConfig:
    base = _config((1.0, 0.0, 0.0))
    return ExperimentConfig(
        runs_per_task=base.runs_per_task,
        temperature=base.temperature,
        summary_max_output_tokens=base.summary_max_output_tokens,
        output_dir=str(tmp_path),
        tasks_path=base.tasks_path,
        baseline_log=str(tmp_path / "baseline.jsonl"),
        tier_order=base.tier_order,
        models=tuple(
            ModelConfig(
                key=model.key,
                model_id=model.model_id,
                provider=model.provider,
                input_price_per_million=model.input_price_per_million,
                output_price_per_million=model.output_price_per_million,
                mock_success_rate=model.mock_success_rate,
            )
            for model in base.models
        ),
    )
