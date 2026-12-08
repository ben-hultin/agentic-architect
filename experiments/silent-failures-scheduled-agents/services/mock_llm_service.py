import hashlib
import json

from models import CompletionResult, ModelConfig, TaskSpec
from silent_wrong_hard_util import silent_trap_names, silent_wrong_report
from verify_util import golden_report, loud_wrong_report


def stable_hash_int(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _mock_outcome_kind(model: ModelConfig, seed: str) -> str:
    roll = stable_hash_int(seed) % 100
    true_pct = int(round(model.mock_true_success_rate * 100))
    silent_pct = int(round(model.mock_silent_rate * 100))
    loud_pct = int(round(model.mock_loud_rate * 100))
    if roll < true_pct:
        return "true"
    if roll < true_pct + silent_pct:
        return "silent"
    if roll < true_pct + silent_pct + loud_pct:
        return "loud"
    return "false_alarm"


def mock_complete(
    prompt: str,
    model: ModelConfig,
    task: TaskSpec | None,
    trial_index: int,
    attempt: int,
    golden_text: str | None = None,
) -> CompletionResult:
    seed = f"{model.key}:{task.id if task else 'unknown'}:{trial_index}:{attempt}"
    if task is None:
        text = golden_text or "{}"
    else:
        kind = _mock_outcome_kind(model, seed)
        text = _text_for_kind(task, kind, seed)
    input_tokens = 900 + max(1, len(prompt) // 4)
    output_tokens = 180 + max(1, len(text) // 4)
    return CompletionResult(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=5 + (stable_hash_int(seed) % 20),
        error=None,
    )


def _text_for_kind(task: TaskSpec, kind: str, seed: str) -> str:
    if kind == "true":
        return golden_report(task)
    if kind == "silent":
        traps = silent_trap_names(task.id)
        if traps:
            trap = traps[stable_hash_int(seed) % len(traps)]
            return silent_wrong_report(task, trap)
        world = task.world_before
        payload = {"ok": True, "world": world, "notes": "unchanged"}
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)
    if kind == "loud":
        return loud_wrong_report(task)
    payload = json.loads(golden_report(task))
    payload["ok"] = False
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)