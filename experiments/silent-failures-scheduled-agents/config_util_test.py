from pathlib import Path

from config_util import load_config

ROOT = Path(__file__).resolve().parent


def test_load_config_has_incident_and_mock_rates():
    config = load_config(ROOT / "config.yaml")
    assert config.silent_incident_usd == 500.0
    assert len(config.models) == 3
    assert config.models[0].mock_silent_rate > 0