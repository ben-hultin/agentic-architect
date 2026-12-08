from pathlib import Path

import yaml

from models import ExperimentConfig, ModelConfig


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = tuple(
        ModelConfig(
            key=item["key"],
            model_id=item["model_id"],
            provider=item["provider"],
            input_price_per_million=float(item["input_price_per_million"]),
            output_price_per_million=float(item["output_price_per_million"]),
            mock_true_success_rate=float(
                item.get("mock_true_success_rate", item.get("mock_success_rate", 0.5))
            ),
            mock_silent_rate=float(item.get("mock_silent_rate", 0.25)),
            mock_loud_rate=float(item.get("mock_loud_rate", 0.20)),
        )
        for item in raw["models"]
    )
    rates = tuple(float(value) for value in raw.get("sensitivity_rates_usd", [raw["human_hourly_rate_usd"]]))
    incidents = tuple(
        float(value)
        for value in raw.get("sensitivity_incident_usd", [raw["silent_incident_usd"]])
    )
    return ExperimentConfig(
        runs_per_task=int(raw["runs_per_task"]),
        max_retries=int(raw.get("max_retries", 0)),
        temperature=float(raw.get("temperature", 0.3)),
        human_hourly_rate_usd=float(raw["human_hourly_rate_usd"]),
        silent_incident_usd=float(raw["silent_incident_usd"]),
        sensitivity_rates_usd=rates,
        sensitivity_incident_usd=incidents,
        output_dir=str(raw.get("output_dir", "results")),
        models=models,
    )