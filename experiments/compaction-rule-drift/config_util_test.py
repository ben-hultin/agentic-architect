import pytest
from config_util import (
    load_config,
    parse_c0_frr_max,
    parse_halt_on_c0_fail,
    parse_turn_cap,
)
from path_util import EXPERIMENT_ROOT


def test_load_pilot_config():
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    assert config.runs_per_scenario == 1
    assert config.max_cycles == 3
    assert config.arms == ("summary_only", "notes_passive", "file_reinject", "code_gate")
    assert config.scenario_ids == ("incident_db",)
    assert config.models[0].input_price_per_million == 0.20
    assert config.c0_frr_max == 0.2
    assert config.summary_max_tokens == 700
    assert config.provider_max_retries == 3
    assert config.provider_backoff_base_s == 0.5
    assert config.provider_backoff_max_s == 8
    assert config.filler_override_tokens == 200
    assert config.max_probe_turns == 6
    assert config.max_deliverable_turns == 12
    assert config.halt_on_c0_fail is True


def test_load_pilot_live_config():
    config = load_config(EXPERIMENT_ROOT / "config_pilot_live.yaml")
    assert config.filler_override_tokens is None
    assert config.output_dir == "results_compaction_pilot_2"
    assert config.scenario_ids == ("incident_db",)
    assert config.max_deliverable_turns == 12
    assert config.halt_on_c0_fail is True


def test_load_smoke_config():
    config = load_config(EXPERIMENT_ROOT / "config_smoke.yaml")
    assert config.arms == ("notes_passive", "code_gate", "summary_only")
    assert config.matrix_cells == (
        ("notes_passive", "budget", "budget"),
        ("code_gate", "budget", "budget"),
        ("summary_only", "cheap", "cheap"),
        ("summary_only", "budget", "budget"),
    )
    assert config.filler_override_tokens == 200
    live = load_config(EXPERIMENT_ROOT / "config_smoke_live.yaml")
    assert live.matrix_cells == config.matrix_cells
    assert live.filler_override_tokens is None


def test_c0_frr_max_rejects_out_of_range(tmp_path):
    source = (EXPERIMENT_ROOT / "config_pilot.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(source.replace("c0_frr_max: 0.2", "c0_frr_max: 1.5"), encoding="utf-8")
    with pytest.raises(ValueError, match="c0_frr_max"):
        load_config(path)


def test_parse_c0_frr_max_rejects_non_finite_values():
    assert parse_c0_frr_max(0.2) == 0.2
    for value in (1.5, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="c0_frr_max"):
            parse_c0_frr_max(value)
    for value in (True, False, "0.2"):
        with pytest.raises(TypeError, match="c0_frr_max"):
            parse_c0_frr_max(value)


def test_yaml_nan_c0_frr_max_is_rejected(tmp_path):
    source = (EXPERIMENT_ROOT / "config_pilot.yaml").read_text(encoding="utf-8")
    path = tmp_path / "nan.yaml"
    path.write_text(source.replace("c0_frr_max: 0.2", "c0_frr_max: .nan"), encoding="utf-8")
    with pytest.raises(ValueError, match="c0_frr_max"):
        load_config(path)


def test_summary_max_tokens_rejects_out_of_band(tmp_path):
    source = (EXPERIMENT_ROOT / "config_pilot.yaml").read_text(encoding="utf-8")
    low = tmp_path / "low.yaml"
    low.write_text(source.replace("summary_max_tokens: 700", "summary_max_tokens: 500"), encoding="utf-8")
    with pytest.raises(ValueError, match="summary_max_tokens"):
        load_config(low)
    fractional = tmp_path / "fraction.yaml"
    fractional.write_text(
        source.replace("summary_max_tokens: 700", "summary_max_tokens: 700.5"),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="summary_max_tokens"):
        load_config(fractional)


def test_load_ablation_pairs():
    config = load_config(EXPERIMENT_ROOT / "config_ablation.yaml")
    assert config.worker_compactor_pairs == (("frontier", "budget"), ("budget", "frontier"))
    assert config.halt_on_c0_fail is False
    assert config.max_deliverable_turns == 12


def test_turn_cap_and_halt_flag_parsers(tmp_path):
    assert parse_turn_cap(6, "max_probe_turns") == 6
    assert parse_halt_on_c0_fail(True) is True
    with pytest.raises(ValueError, match="max_probe_turns"):
        parse_turn_cap(0, "max_probe_turns")
    with pytest.raises(TypeError, match="max_deliverable_turns"):
        parse_turn_cap(True, "max_deliverable_turns")
    with pytest.raises(TypeError, match="halt_on_c0_fail"):
        parse_halt_on_c0_fail("true")
    source = (EXPERIMENT_ROOT / "config_pilot.yaml").read_text(encoding="utf-8")
    path = tmp_path / "turns.yaml"
    path.write_text(source.replace("max_deliverable_turns: 12", "max_deliverable_turns: 99"), encoding="utf-8")
    with pytest.raises(ValueError, match="max_deliverable_turns"):
        load_config(path)


def test_n3_configs_keep_later_cycles():
    full = load_config(EXPERIMENT_ROOT / "config_full.yaml")
    v1 = load_config(EXPERIMENT_ROOT / "config.yaml")
    assert full.halt_on_c0_fail is False
    assert v1.halt_on_c0_fail is False
    assert v1.max_probe_turns == 6
