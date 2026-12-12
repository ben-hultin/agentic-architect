import pytest
from analyze import _frr_max
from config_util import load_config, parse_c0_frr_override
from path_util import EXPERIMENT_ROOT

_CONFIG = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")


def test_override_rejects_non_numeric_and_non_finite(tmp_path):
    for token in ("abc", "true", "false"):
        with pytest.raises(TypeError, match="c0_frr_max"):
            parse_c0_frr_override(token)
    for token in ("nan", "inf", "-inf", "1.5", "-0.1"):
        with pytest.raises(ValueError, match="c0_frr_max"):
            parse_c0_frr_override(token)
    assert parse_c0_frr_override("0.2") == 0.2


def test_analyze_override_uses_shared_parser():
    args = type("Args", (), {"c0_frr_max": "true", "config": "config_pilot.yaml"})()
    with pytest.raises(TypeError, match="c0_frr_max"):
        _frr_max(_CONFIG, args)
    args.c0_frr_max = "nan"
    with pytest.raises(ValueError, match="c0_frr_max"):
        _frr_max(_CONFIG, args)
    args.c0_frr_max = None
    assert _frr_max(_CONFIG, args) == 0.2
