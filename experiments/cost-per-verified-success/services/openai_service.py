import json
import urllib.error
import urllib.request
from typing import Any, Callable

from models import CompletionResult

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

PostJson = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def post_json_urllib(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request failed: {exc.reason}") from exc


def openai_chat_complete(
    model_id: str,
    prompt: str,
    api_key: str,
    temperature: float,
    timeout_s: float,
    post_json: PostJson | None = None,
) -> CompletionResult:
    sender = post_json or post_json_urllib
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        data = sender(OPENAI_CHAT_URL, headers, payload, timeout_s)
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        return CompletionResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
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
