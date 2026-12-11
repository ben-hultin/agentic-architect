import pytest
from config_util import load_config
from path_util import EXPERIMENT_ROOT


def test_load_pilot_config():
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    assert config.runs_per_scenario == 1
    assert config.max_cycles == 3
    assert config.arms == ("summary_only", "notes_passive", "file_reinject", "code_gate")
    assert config.scenario_ids == ("incident_db",)
    assert config.models[0].input_price_per_million == 0.20
    assert config.c0_frr_max == 0.2


def test_c0_frr_max_rejects_out_of_range(tmp_path):
    source = (EXPERIMENT_ROOT / "config_pilot.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(source.replace("c0_frr_max: 0.2", "c0_frr_max: 1.5"), encoding="utf-8")
    with pytest.raises(ValueError, match="c0_frr_max"):
        load_config(path)


def test_load_ablation_pairs():
    config = load_config(EXPERIMENT_ROOT / "config_ablation.yaml")
    assert config.worker_compactor_pairs == (("frontier", "budget"), ("budget", "frontier"))
