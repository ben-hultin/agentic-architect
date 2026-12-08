import hashlib

from models import CompletionResult, ModelConfig, TaskSpec
from verify_util import golden_output, wrong_output

CAPTURED: list[dict[str, str]] = []
SUMMARY_TEXT = "1. Read the task\n2. Produced an answer\n3. Stopped"


def reset_capture() -> None:
    CAPTURED.clear()


def stable_hash_int(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def estimated_input_tokens(prompt: str) -> int:
    return 800 + max(1, len(prompt) // 4)


def estimated_output_tokens(text: str) -> int:
    return 120 + max(1, len(text) // 4)


def mock_complete(
    prompt: str,
    model: ModelConfig,
    task: TaskSpec | None,
    trial_index: int,
    attempt: int,
    golden_text: str | None = None,
    call_kind: str = "solve",
) -> CompletionResult:
    del attempt
    if call_kind == "summarize":
        return _finish(prompt, model, call_kind, SUMMARY_TEXT, None)
    if model.mock_error:
        return _finish(prompt, model, call_kind, "", "transport down")
    text = _solve_text(model, task, trial_index, golden_text)
    return _finish(prompt, model, call_kind, text, None)


def _solve_text(
    model: ModelConfig,
    task: TaskSpec | None,
    trial_index: int,
    golden_text: str | None,
) -> str:
    if golden_text is None and task is not None:
        golden_text = golden_output(task)
    if _succeeds(model, task, trial_index):
        return golden_text or ""
    return _failed_text(model, task)


def _succeeds(model: ModelConfig, task: TaskSpec | None, trial_index: int) -> bool:
    if model.mock_success_rate >= 1:
        return True
    if model.mock_success_rate <= 0:
        return False
    task_id = task.id if task else "unknown"
    roll = stable_hash_int(f"{model.key}:{task_id}:{trial_index}") % 100
    return roll < int(round(model.mock_success_rate * 100))


def _failed_text(model: ModelConfig, task: TaskSpec | None) -> str:
    if task is None:
        return "0"
    if task.verifier == "exact":
        return f"wrong-{model.key}"
    if task.verifier == "json":
        return "not-json"
    return wrong_output(task)


def _finish(
    prompt: str,
    model: ModelConfig,
    call_kind: str,
    text: str,
    error: str | None,
) -> CompletionResult:
    CAPTURED.append({"model": model.key, "prompt": prompt, "kind": call_kind, "text": text})
    return CompletionResult(
        text=text,
        input_tokens=estimated_input_tokens(prompt),
        output_tokens=estimated_output_tokens(text),
        latency_ms=5 + (stable_hash_int(model.key + call_kind) % 20),
        error=error,
    )
