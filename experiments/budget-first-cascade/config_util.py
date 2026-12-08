from pathlib import Path

import yaml

from models import ExperimentConfig, ModelConfig

DEFAULT_TIERS = ("budget", "cheap", "frontier")


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = tuple(_model(item) for item in raw["models"])
    tiers = raw.get("tier_order", list(DEFAULT_TIERS))
    return ExperimentConfig(
        runs_per_task=int(raw["runs_per_task"]),
        temperature=float(raw.get("temperature", 0.3)),
        summary_max_output_tokens=int(raw.get("summary_max_output_tokens", 256)),
        output_dir=str(raw.get("output_dir", "results_cascade")),
        tasks_path=str(raw["tasks_path"]),
        baseline_log=str(raw["baseline_log"]),
        tier_order=tuple(str(key) for key in tiers),
        models=models,
    )


def _model(item: dict) -> ModelConfig:
    return ModelConfig(
        key=item["key"],
        model_id=item["model_id"],
        provider=item["provider"],
        input_price_per_million=float(item["input_price_per_million"]),
        output_price_per_million=float(item["output_price_per_million"]),
        mock_success_rate=float(item.get("mock_success_rate", 0.5)),
        mock_error=bool(item.get("mock_error", False)),
    )


def models_in_order(config: ExperimentConfig) -> tuple[ModelConfig, ...]:
    if not config.tier_order:
        raise ValueError("tier_order is empty")
    by_key = {model.key: model for model in config.models}
    missing = [key for key in config.tier_order if key not in by_key]
    if missing:
        raise ValueError(f"tier_order keys missing from models: {missing}")
    return tuple(by_key[key] for key in config.tier_order)
