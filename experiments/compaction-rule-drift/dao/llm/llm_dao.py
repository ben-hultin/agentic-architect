import time
from collections.abc import Callable
from typing import Any

from models import (
    DEFAULT_PROVIDER_BACKOFF_BASE_S,
    DEFAULT_PROVIDER_BACKOFF_MAX_S,
    DEFAULT_PROVIDER_MAX_RETRIES,
    CompletionResult,
    ModelConfig,
)
from services.gemini_service import (
    GenerateContentFn,
    gemini_chat_complete,
    resolve_gemini_api_key,
)
from services.mock_llm_service import mock_complete

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"
DEFAULT_TIMEOUT_S = 60.0
_MISSING_KEY_MSG = (
    f"{GEMINI_API_KEY_ENV} or {GOOGLE_API_KEY_ENV} is not set. "
    "Set one in .env (see .env.example) or the process environment; do not commit keys."
)


def complete_prompt(
    prompt: str,
    model: ModelConfig,
    *,
    dry_run: bool,
    task_id: str,
    trial_index: int,
    attempt: int,
    temperature: float = 0.3,
    call_kind: str = "worker",
    meta: dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
    thinking_level: str = "low",
    provider_max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
    provider_backoff_base_s: float = DEFAULT_PROVIDER_BACKOFF_BASE_S,
    provider_backoff_max_s: float = DEFAULT_PROVIDER_BACKOFF_MAX_S,
    generate_content: GenerateContentFn | None = None,
    sleep: Callable[[float], None] | None = None,
) -> CompletionResult:
    if dry_run or model.provider == "mock":
        return mock_complete(
            prompt=prompt,
            model=model,
            task_id=task_id,
            trial_index=trial_index,
            attempt=attempt,
            call_kind=call_kind,
            meta=meta or {},
            max_output_tokens=max_output_tokens,
            thinking_level=thinking_level,
        )
    return _live_gemini(
        prompt,
        model,
        temperature,
        max_output_tokens,
        thinking_level,
        provider_max_retries,
        provider_backoff_base_s,
        provider_backoff_max_s,
        generate_content,
        sleep,
    )


def _live_gemini(
    prompt: str,
    model: ModelConfig,
    temperature: float,
    max_output_tokens: int | None,
    thinking_level: str,
    provider_max_retries: int,
    provider_backoff_base_s: float,
    provider_backoff_max_s: float,
    generate_content: GenerateContentFn | None,
    sleep: Callable[[float], None] | None,
) -> CompletionResult:
    if model.provider != "gemini":
        raise ValueError(f"unsupported provider: {model.provider}")
    api_key = resolve_gemini_api_key()
    if not api_key:
        raise RuntimeError(_MISSING_KEY_MSG)
    started = time.monotonic()
    result = gemini_chat_complete(
        model_id=model.model_id,
        prompt=prompt,
        api_key=api_key,
        temperature=temperature,
        timeout_s=DEFAULT_TIMEOUT_S,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        max_retries=provider_max_retries,
        backoff_base_s=provider_backoff_base_s,
        backoff_max_s=provider_backoff_max_s,
        generate_content=generate_content,
        sleep=sleep,
    )
    return _with_latency(result, started)


def _with_latency(result: CompletionResult, started: float) -> CompletionResult:
    return CompletionResult(
        text=result.text,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=int((time.monotonic() - started) * 1000),
        error=result.error,
    )
