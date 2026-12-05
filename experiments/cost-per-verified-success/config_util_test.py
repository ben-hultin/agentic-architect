from pathlib import Path

from config_util import load_config


def test_load_config_reads_three_models():
    config = load_config(Path(__file__).resolve().parent / "config.yaml")
    assert config.runs_per_task == 5
    assert len(config.models) == 3
    assert {model.key for model in config.models} == {"budget", "cheap", "frontier"}
    by_key = {model.key: model for model in config.models}
    assert by_key["budget"].model_id == "gemini-3.1-flash-lite"
    assert by_key["cheap"].model_id == "gemini-3.6-flash"
    assert config.human_hourly_rate_usd == 80
    assert 80.0 in config.sensitivity_rates_usd
