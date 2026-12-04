from pathlib import Path

from config_util import load_config


def test_load_config_reads_both_models():
    config = load_config(Path(__file__).resolve().parent / "config.yaml")
    assert config.runs_per_task == 5
    assert len(config.models) == 2
    assert {model.key for model in config.models} == {"cheap", "frontier"}
    assert config.human_hourly_rate_usd == 80
    assert 80.0 in config.sensitivity_rates_usd
