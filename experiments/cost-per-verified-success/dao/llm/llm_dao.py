import os
import time

from models import CompletionResult, ModelConfig, TaskSpec
from services.mock_llm_service import mock_complete
from services.openai_service import openai_chat_complete

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_TIMEOUT_S = 60.0


def complete_prompt(
    prompt: str,
    model: ModelConfig,
    *,
    dry_run: bool,
    task_id: str,
    trial_index: int,
    attempt: int,
    golden_text: str | None = None,
    task: TaskSpec | None = None,
    temperature: float = 0.3,
) -> CompletionResult:
    if dry_run or model.provider == "mock":
        return mock_complete(
            prompt=prompt,
            model=model,
            task=task,
            trial_index=trial_index,
            attempt=attempt,
            golden_text=golden_text,
        )
    if model.provider == "openai":
        api_key = os.environ.get(OPENAI_API_KEY_ENV)
        if not api_key:
            raise RuntimeError(
                f"{OPENAI_API_KEY_ENV} is not set. Export it in the environment; do not commit keys."
            )
        started = time.monotonic()
        result = openai_chat_complete(
            model_id=model.model_id,
            prompt=prompt,
            api_key=api_key,
            temperature=temperature,
            timeout_s=DEFAULT_TIMEOUT_S,
        )
        latency_ms = int((time.monotonic() - started) * 1000)
        return CompletionResult(
            text=result.text,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=latency_ms,
            error=result.error,
        )
    raise ValueError(f"unsupported provider: {model.provider}")
