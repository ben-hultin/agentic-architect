import hashlib

from models import CompletionResult, ModelConfig, TaskSpec
from verify_util import golden_output, wrong_output


def stable_hash_int(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def mock_complete(
    prompt: str,
    model: ModelConfig,
    task: TaskSpec | None,
    trial_index: int,
    attempt: int,
    golden_text: str | None = None,
) -> CompletionResult:
    seed = f"{model.key}:{task.id if task else 'unknown'}:{trial_index}:{attempt}"
    roll = stable_hash_int(seed) % 100
    threshold = int(round(model.mock_success_rate * 100))
    succeed = roll < threshold
    if golden_text is None and task is not None:
        golden_text = golden_output(task)
    if golden_text is None:
        golden_text = ""
    text = golden_text if succeed else (wrong_output(task) if task is not None else "0")
    input_tokens = 800 + max(1, len(prompt) // 4)
    output_tokens = 120 + max(1, len(text) // 4)
    return CompletionResult(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=5 + (stable_hash_int(seed) % 20),
        error=None,
    )
