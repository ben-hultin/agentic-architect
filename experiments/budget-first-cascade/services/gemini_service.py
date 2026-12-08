import os
from typing import Any, Callable

from models import CompletionResult

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"


def resolve_gemini_api_key() -> str | None:
    return os.environ.get(GEMINI_API_KEY_ENV) or os.environ.get(GOOGLE_API_KEY_ENV)


def gemini_chat_complete(
    model_id: str,
    prompt: str,
    api_key: str,
    temperature: float,
    timeout_s: float,
    generate_content: Callable[..., Any] | None = None,
) -> CompletionResult:
    try:
        caller = generate_content or _default_generate(api_key, timeout_s)
        response = caller(model_id, prompt, _config(temperature))
        return _from_response(response)
    except Exception as exc:
        return CompletionResult(
            text="",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            error=str(exc),
        )


def _default_generate(api_key: str, timeout_s: float) -> Callable[..., Any]:
    from google import genai
    from google.genai import types
    from services.gemini_service_util import request_timeout_ms

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=request_timeout_ms(timeout_s)),
    )

    def generate(model: str, contents: str, config: Any) -> Any:
        return client.models.generate_content(model=model, contents=contents, config=config)

    return generate


def _config(temperature: float) -> Any:
    from services.gemini_service_util import build_generate_content_config

    return build_generate_content_config(temperature)


def _from_response(response: Any) -> CompletionResult:
    usage = getattr(response, "usage_metadata", None)
    return CompletionResult(
        text=response.text or "",
        input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
        output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
        latency_ms=0,
        error=None,
    )
