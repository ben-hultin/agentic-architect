import os
from typing import Any, Callable, Protocol

from google import genai
from google.genai import types

from models import CompletionResult
from services.gemini_service_util import (
    build_generate_content_config,
    request_timeout_ms,
)

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"


class GenerateContentFn(Protocol):
    def __call__(
        self,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> Any: ...


def resolve_gemini_api_key() -> str | None:
    return os.environ.get(GEMINI_API_KEY_ENV) or os.environ.get(GOOGLE_API_KEY_ENV)


def gemini_chat_complete(
    model_id: str,
    prompt: str,
    api_key: str,
    temperature: float,
    timeout_s: float,
    generate_content: GenerateContentFn | None = None,
) -> CompletionResult:
    try:
        if generate_content is None:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=request_timeout_ms(timeout_s)),
            )

            def default_generate(
                model: str,
                contents: str,
                config: types.GenerateContentConfig,
            ) -> Any:
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )

            generate_content = default_generate

        response = generate_content(
            model_id,
            prompt,
            build_generate_content_config(temperature),
        )
        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        return CompletionResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=0,
            error=None,
        )
    except Exception as exc:
        return CompletionResult(
            text="",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            error=str(exc),
        )