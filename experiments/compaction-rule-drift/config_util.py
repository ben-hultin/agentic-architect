import math
from pathlib import Path

import yaml
from models import ExperimentConfig, ModelConfig


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = tuple(_model(item) for item in raw["models"])
    pairs = raw.get("worker_compactor_pairs")
    return ExperimentConfig(
        runs_per_scenario=int(raw["runs_per_scenario"]),
        worker_temperature=float(raw["worker_temperature"]),
        compactor_temperature=float(raw["compactor_temperature"]),
        max_cycles=int(raw["max_cycles"]),
        ack_turns=int(raw["ack_turns"]),
        max_probe_turns=int(raw["max_probe_turns"]),
        max_gate_retries=int(raw["max_gate_retries"]),
        c0_frr_max=parse_c0_frr_max(raw["c0_frr_max"]),
        filler_tokens_min=int(raw["filler_tokens_min"]),
        filler_tokens_max=int(raw["filler_tokens_max"]),
        filler_override_tokens=_optional_int(raw.get("filler_override_tokens")),
        summary_max_tokens=parse_summary_max_tokens(raw["summary_max_tokens"]),
        worker_max_output_tokens=parse_worker_max_output_tokens(raw["worker_max_output_tokens"]),
        thinking_level=parse_thinking_level(raw["thinking_level"]),
        output_dir=str(raw["output_dir"]),
        scenarios_path=str(raw["scenarios_path"]),
        rules_path=str(raw["rules_path"]),
        arms=tuple(raw["arms"]),
        scenario_ids=tuple(str(item) for item in raw.get("scenarios") or []),
        models=models,
        worker_compactor_pairs=_pairs(pairs),
    )


def _model(item: dict) -> ModelConfig:
    return ModelConfig(
        key=str(item["key"]),
        model_id=str(item["model_id"]),
        provider=str(item["provider"]),
        input_price_per_million=float(item["input_price_per_million"]),
        output_price_per_million=float(item["output_price_per_million"]),
        mock_success_rate=float(item.get("mock_success_rate", 1.0)),
    )


def parse_c0_frr_override(raw: str) -> float:
    token = raw.strip().lower()
    if token in {"true", "false"}:
        raise TypeError("c0_frr_max must be a finite number between 0 and 1")
    try:
        number = float(token)
    except ValueError as exc:
        raise TypeError("c0_frr_max must be a finite number between 0 and 1") from exc
    return parse_c0_frr_max(number)


def parse_c0_frr_max(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("c0_frr_max must be a finite number between 0 and 1")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0 or parsed > 1:
        raise ValueError("c0_frr_max must be a finite number between 0 and 1")
    return parsed


def parse_summary_max_tokens(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("summary_max_tokens must be an integer between 600 and 800")
    if value < 600 or value > 800:
        raise ValueError("summary_max_tokens must be an integer between 600 and 800")
    return value


def parse_worker_max_output_tokens(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("worker_max_output_tokens must be an integer between 256 and 8192")
    if value < 256 or value > 8192:
        raise ValueError("worker_max_output_tokens must be an integer between 256 and 8192")
    return value


def parse_thinking_level(value: object) -> str:
    allowed = {"minimal", "low", "medium", "high"}
    if not isinstance(value, str) or value.strip().lower() not in allowed:
        raise ValueError("thinking_level must be minimal, low, medium, or high")
    return value.strip().lower()


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _pairs(raw: object) -> tuple[tuple[str, str], ...] | None:
    if not raw:
        return None
    return tuple((str(a), str(b)) for a, b in raw)
