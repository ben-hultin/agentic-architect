import uuid
from datetime import datetime, timezone

from cascade_state_util import CascadeState
from models import EXCERPT_CHARS, JobOutcome, RunRecord, TaskSpec


def success_record(task: TaskSpec, trial_index: int, state: CascadeState, passing_model: str, retries: int) -> RunRecord:
    return _record(
        task=task,
        trial_index=trial_index,
        state=state,
        retries=retries,
        verified=True,
        passing_model=passing_model,
        outcome="true_success",
        caught_silent=state.saw_silent,
        error=None,
    )


def failure_record(
    task: TaskSpec,
    trial_index: int,
    state: CascadeState,
    outcome: JobOutcome,
    retries: int,
) -> RunRecord:
    return _record(
        task=task,
        trial_index=trial_index,
        state=state,
        retries=retries,
        verified=False,
        passing_model=None,
        outcome=outcome,
        caught_silent=False,
        error=state.last_error,
    )


def _record(
    task: TaskSpec,
    trial_index: int,
    state: CascadeState,
    retries: int,
    verified: bool,
    passing_model: str | None,
    outcome: JobOutcome,
    caught_silent: bool,
    error: str | None,
) -> RunRecord:
    return RunRecord(
        run_id=uuid.uuid4().hex[:12],
        task_id=task.id,
        trial_index=trial_index,
        retries=retries,
        input_tokens=state.input_tokens,
        output_tokens=state.output_tokens,
        token_cost_usd=state.token_cost_usd,
        verified=verified,
        passing_model=passing_model,
        outcome=outcome,
        caught_silent=caught_silent,
        latency_ms=state.latency_ms,
        error=error,
        output_excerpt=_excerpt(state.text),
        timestamp=datetime.now(timezone.utc).isoformat(),
        attempts=state.attempts,
    )


def _excerpt(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) <= EXCERPT_CHARS:
        return compact
    return compact[: EXCERPT_CHARS - 3] + "..."
