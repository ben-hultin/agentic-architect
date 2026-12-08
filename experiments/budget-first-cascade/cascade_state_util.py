from dataclasses import dataclass, replace

from cost_util import token_cost_usd
from models import AttemptKind, AttemptRecord, CompletionResult, EXCERPT_CHARS, JobOutcome, ModelConfig


@dataclass(frozen=True)
class CascadeState:
    prompt: str
    attempts: tuple[AttemptRecord, ...]
    input_tokens: int
    output_tokens: int
    token_cost_usd: float
    latency_ms: int
    text: str
    saw_silent: bool
    last_error: str | None


def initial_state(prompt: str) -> CascadeState:
    return CascadeState(
        prompt=prompt,
        attempts=(),
        input_tokens=0,
        output_tokens=0,
        token_cost_usd=0.0,
        latency_ms=0,
        text="",
        saw_silent=False,
        last_error=None,
    )


def with_attempt(
    state: CascadeState,
    model: ModelConfig,
    completion: CompletionResult,
    kind: AttemptKind,
    outcome: JobOutcome | None,
    error: str | None,
) -> CascadeState:
    cost = token_cost_usd(
        completion.input_tokens,
        completion.output_tokens,
        model.input_price_per_million,
        model.output_price_per_million,
    )
    attempt = AttemptRecord(
        tier_key=model.key,
        model_id=model.model_id,
        kind=kind,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        token_cost_usd=cost,
        outcome=outcome,
        error=error,
        output_excerpt=_excerpt(completion.text),
    )
    return replace(
        state,
        attempts=state.attempts + (attempt,),
        input_tokens=state.input_tokens + completion.input_tokens,
        output_tokens=state.output_tokens + completion.output_tokens,
        token_cost_usd=state.token_cost_usd + cost,
        latency_ms=state.latency_ms + completion.latency_ms,
        text=completion.text if kind == "solve" else state.text,
        last_error=error if kind == "solve" else state.last_error,
    )


def _excerpt(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) <= EXCERPT_CHARS:
        return compact
    return compact[: EXCERPT_CHARS - 3] + "..."
