from dataclasses import dataclass
from typing import Any, Literal

USD_PER_MILLION_TOKENS = 1_000_000.0
WILSON_Z_95 = 1.96
EXCERPT_CHARS = 240
SCHEMA_VERSION = 1

JobOutcome = Literal["true_success", "silent_failure", "loud_failure"]
AttemptKind = Literal["solve", "summarize"]


@dataclass(frozen=True)
class ModelConfig:
    key: str
    model_id: str
    provider: str
    input_price_per_million: float
    output_price_per_million: float
    mock_success_rate: float
    mock_error: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    runs_per_task: int
    temperature: float
    summary_max_output_tokens: int
    output_dir: str
    tasks_path: str
    baseline_log: str
    tier_order: tuple[str, ...]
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
class AttemptRecord:
    tier_key: str
    model_id: str
    kind: AttemptKind
    input_tokens: int
    output_tokens: int
    token_cost_usd: float
    outcome: JobOutcome | None
    error: str | None
    output_excerpt: str


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    task_id: str
    trial_index: int
    retries: int
    input_tokens: int
    output_tokens: int
    token_cost_usd: float
    verified: bool
    passing_model: str | None
    outcome: JobOutcome
    caught_silent: bool
    latency_ms: int
    error: str | None
    output_excerpt: str
    timestamp: str
    attempts: tuple[AttemptRecord, ...]
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class TaskSummary:
    task_id: str
    n: int
    verified: int
    success_rate: float
    input_tokens: int
    output_tokens: int
    total_token_cost_usd: float
    mean_retries: float
    passed_by: dict[str, int]


@dataclass(frozen=True)
class CascadeSummary:
    n: int
    verified: int
    success_rate: float
    success_rate_ci: tuple[float, float] | None
    input_tokens: int
    output_tokens: int
    total_token_cost_usd: float
    token_cpvs: float | None
    mean_retries: float
    passed_by: dict[str, int]
    residual_silent: int
    caught_silent: int
    by_task: tuple[TaskSummary, ...]


@dataclass(frozen=True)
class BaselineGroup:
    name: str
    n: int
    verified: int
    success_rate: float
    input_tokens: int
    output_tokens: int
    total_token_cost_usd: float
    token_cpvs: float | None
