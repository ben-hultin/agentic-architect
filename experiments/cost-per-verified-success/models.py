from dataclasses import dataclass
from typing import Any


USD_PER_MILLION_TOKENS = 1_000_000.0
MINUTES_PER_HOUR = 60.0
WILSON_Z_95 = 1.96
EXCERPT_CHARS = 240
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ModelConfig:
    key: str
    model_id: str
    provider: str
    input_price_per_million: float
    output_price_per_million: float
    mock_success_rate: float


@dataclass(frozen=True)
class ExperimentConfig:
    runs_per_task: int
    max_retries: int
    temperature: float
    human_hourly_rate_usd: float
    sensitivity_rates_usd: tuple[float, ...]
    output_dir: str
    models: tuple[ModelConfig, ...]


@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    prompt: str
    verifier: str
    expected: Any = None
    python_function: str | None = None
    python_cases: tuple[dict, ...] | None = None


@dataclass(frozen=True)
class CompletionResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    error: str | None = None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    task_id: str
    model_key: str
    model_id: str
    trial_index: int
    retries: int
    input_tokens: int
    output_tokens: int
    token_cost_usd: float
    verified: bool
    human_fix_minutes: float
    latency_ms: int
    error: str | None
    output_excerpt: str
    timestamp: str
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class GroupSummary:
    name: str
    n: int
    verified: int
    success_rate: float
    success_rate_ci: tuple[float, float] | None
    total_token_cost_usd: float
    total_human_cost_usd: float
    token_cpvs: float | None
    loaded_cpvs: float | None
    mean_token_cost_usd: float
    stdev_token_cost_usd: float | None
    mean_retries: float
    mean_human_minutes: float
    mean_human_minutes_on_failures: float | None


@dataclass(frozen=True)
class Analysis:
    overall: GroupSummary
    by_model: tuple[GroupSummary, ...]
    by_task: tuple[GroupSummary, ...]
    by_model_task: tuple[GroupSummary, ...]
    hourly_rate: float


@dataclass(frozen=True)
class SensitivityRow:
    model_key: str
    hourly_rate: float
    loaded_cpvs: float | None
