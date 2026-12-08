from dataclasses import dataclass
from typing import Any, Literal

USD_PER_MILLION_TOKENS = 1_000_000.0
MINUTES_PER_HOUR = 60.0
WILSON_Z_95 = 1.96
EXCERPT_CHARS = 240
SCHEMA_VERSION = 1

JobOutcome = Literal["true_success", "silent_failure", "loud_failure", "false_alarm"]


@dataclass(frozen=True)
class ModelConfig:
    key: str
    model_id: str
    provider: str
    input_price_per_million: float
    output_price_per_million: float
    mock_true_success_rate: float
    mock_silent_rate: float
    mock_loud_rate: float


@dataclass(frozen=True)
class ExperimentConfig:
    runs_per_task: int
    max_retries: int
    temperature: float
    human_hourly_rate_usd: float
    silent_incident_usd: float
    sensitivity_rates_usd: tuple[float, ...]
    sensitivity_incident_usd: tuple[float, ...]
    output_dir: str
    models: tuple[ModelConfig, ...]


@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    prompt: str
    world_before: dict[str, Any]
    expected_world: dict[str, Any]
    distractor_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompletionResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    error: str | None = None


@dataclass(frozen=True)
class ParsedJobReport:
    claimed_ok: bool
    world: dict[str, Any] | None
    parse_error: str | None = None


@dataclass(frozen=True)
class Classification:
    outcome: JobOutcome
    claimed_ok: bool
    world_ok: bool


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
    outcome: JobOutcome
    claimed_ok: bool
    world_ok: bool
    detection_hours: float
    latency_ms: int
    error: str | None
    output_excerpt: str
    timestamp: str
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class GroupSummary:
    name: str
    n: int
    true_success: int
    silent: int
    loud: int
    false_alarm: int
    true_success_rate: float
    true_success_rate_ci: tuple[float, float] | None
    silent_failure_rate: float
    silent_failure_rate_ci: tuple[float, float] | None
    conditional_silent_rate: float | None
    dashboard_gap: float
    total_token_cost_usd: float
    silent_token_cost_usd: float
    total_detection_cost_usd: float
    silent_incident_cost_usd: float
    loaded_silent_cost_usd: float
    mean_token_cost_usd: float
    stdev_token_cost_usd: float | None
    mean_retries: float
    mean_detection_hours: float
    mean_detection_hours_on_silent: float | None


@dataclass(frozen=True)
class Analysis:
    overall: GroupSummary
    by_model: tuple[GroupSummary, ...]
    by_task: tuple[GroupSummary, ...]
    by_model_task: tuple[GroupSummary, ...]
    hourly_rate: float
    silent_incident_usd: float


@dataclass(frozen=True)
class SensitivityRow:
    model_key: str
    hourly_rate: float
    silent_incident_usd: float
    loaded_silent_cost_usd: float