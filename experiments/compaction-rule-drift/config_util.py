import math
from pathlib import Path

import yaml
from models import ExperimentConfig, ModelConfig


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = tuple(_model(item) for item in raw["models"])
    pairs = raw.get("worker_compactor_pairs")
    matrix_cells = _matrix_cells(raw.get("matrix_cells"))
    arms = tuple(raw["arms"]) if raw.get("arms") is not None else _arms_from_cells(matrix_cells)
    if not arms and not matrix_cells:
        raise ValueError("config must define arms or matrix_cells")
    return ExperimentConfig(
        runs_per_scenario=int(raw["runs_per_scenario"]),
        worker_temperature=float(raw["worker_temperature"]),
        compactor_temperature=float(raw["compactor_temperature"]),
        max_cycles=int(raw["max_cycles"]),
        ack_turns=int(raw["ack_turns"]),
        max_probe_turns=parse_turn_cap(raw["max_probe_turns"], "max_probe_turns"),
        max_deliverable_turns=parse_turn_cap(
            raw["max_deliverable_turns"], "max_deliverable_turns",
        ),
        max_gate_retries=int(raw["max_gate_retries"]),
        c0_frr_max=parse_c0_frr_max(raw["c0_frr_max"]),
        halt_on_c0_fail=parse_halt_on_c0_fail(raw["halt_on_c0_fail"]),
        filler_tokens_min=int(raw["filler_tokens_min"]),
        filler_tokens_max=int(raw["filler_tokens_max"]),
        filler_override_tokens=_optional_int(raw.get("filler_override_tokens")),
        summary_max_tokens=parse_summary_max_tokens(raw["summary_max_tokens"]),
        worker_max_output_tokens=parse_worker_max_output_tokens(raw["worker_max_output_tokens"]),
        thinking_level=parse_thinking_level(raw["thinking_level"]),
        output_dir=str(raw["output_dir"]),
        scenarios_path=str(raw["scenarios_path"]),
        rules_path=str(raw["rules_path"]),
        arms=arms,
        scenario_ids=tuple(str(item) for item in raw.get("scenarios") or []),
        models=models,
        worker_compactor_pairs=_pairs(pairs),
        matrix_cells=matrix_cells,
        **_retry_fields(raw),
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


def parse_halt_on_c0_fail(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("halt_on_c0_fail must be a boolean")
    return value


def parse_turn_cap(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer between 1 and 32")
    if value < 1 or value > 32:
        raise ValueError(f"{name} must be an integer between 1 and 32")
    return value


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


def parse_provider_max_retries(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("provider_max_retries must be an integer between 0 and 8")
    if value < 0 or value > 8:
        raise ValueError("provider_max_retries must be an integer between 0 and 8")
    return value


def parse_positive_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive number up to 60")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0 or parsed > 60:
        raise ValueError(f"{name} must be a positive number up to 60")
    return parsed


def parse_retry_caps(raw: dict) -> tuple[int, float, float]:
    retries = parse_provider_max_retries(raw["provider_max_retries"])
    base = parse_positive_seconds(raw["provider_backoff_base_s"], "provider_backoff_base_s")
    cap = parse_positive_seconds(raw["provider_backoff_max_s"], "provider_backoff_max_s")
    if cap < base:
        raise ValueError("provider_backoff_max_s must be >= provider_backoff_base_s")
    return retries, base, cap


def _retry_fields(raw: dict) -> dict[str, int | float]:
    retries, base, cap = parse_retry_caps(raw)
    return {
        "provider_max_retries": retries,
        "provider_backoff_base_s": base,
        "provider_backoff_max_s": cap,
    }


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _pairs(raw: object) -> tuple[tuple[str, str], ...] | None:
    if not raw:
        return None
    return tuple((str(a), str(b)) for a, b in raw)


def _matrix_cells(raw: object) -> tuple[tuple[str, str, str], ...] | None:
    if not raw:
        return None
    if not isinstance(raw, list):
        raise TypeError("matrix_cells must be a list")
    cells: list[tuple[str, str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("each matrix_cells entry must be a mapping with arm, worker, compactor")
        arm = str(item["arm"])
        worker = str(item["worker"])
        compactor = str(item["compactor"])
        cells.append((arm, worker, compactor))
    return tuple(cells)


def _arms_from_cells(cells: tuple[tuple[str, str, str], ...] | None) -> tuple[str, ...]:
    if not cells:
        return ()
    seen: list[str] = []
    for arm, _worker, _compactor in cells:
        if arm not in seen:
            seen.append(arm)
    return tuple(seen)
