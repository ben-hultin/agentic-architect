import uuid
from datetime import datetime, timezone
from pathlib import Path

from classify_util import classify_job
from cost_util import token_cost_usd
from dao.llm.llm_dao import complete_prompt
from log_util import append_jsonl, write_jsonl
from models import EXCERPT_CHARS, ExperimentConfig, RunRecord, TaskSpec
from services.mock_llm_service import stable_hash_int
from verify_util import golden_output


SIMULATED_DETECTION_BASE_HOURS = {
    "budget": 18.0,
    "cheap": 12.0,
    "frontier": 4.0,
}


def simulated_detection_hours(
    model_key: str,
    task_id: str,
    trial_index: int,
    outcome: str,
) -> float:
    if outcome != "silent_failure":
        return 0.0
    base = SIMULATED_DETECTION_BASE_HOURS.get(model_key, 10.0)
    jitter = stable_hash_int(f"detect:{model_key}:{task_id}:{trial_index}") % 5
    return base + jitter


def excerpt(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) <= EXCERPT_CHARS:
        return compact
    return compact[: EXCERPT_CHARS - 3] + "..."


def run_one(
    task: TaskSpec,
    model,
    trial_index: int,
    config: ExperimentConfig,
    dry_run: bool,
    simulate_detection_time: bool,
) -> RunRecord:
    input_tokens = 0
    output_tokens = 0
    latency_ms = 0
    text = ""
    error = None
    classification = classify_job(task, "")
    retries = 0
    golden = golden_output(task)
    for attempt in range(config.max_retries + 1):
        completion = complete_prompt(
            prompt=task.prompt,
            model=model,
            dry_run=dry_run,
            task_id=task.id,
            trial_index=trial_index,
            attempt=attempt,
            golden_text=golden,
            task=task,
            temperature=config.temperature,
        )
        input_tokens += completion.input_tokens
        output_tokens += completion.output_tokens
        latency_ms += completion.latency_ms
        text = completion.text
        error = completion.error
        retries = attempt
        if completion.error:
            continue
        classification = classify_job(task, completion.text)
        if classification.outcome == "true_success":
            break
    token_cost = token_cost_usd(
        input_tokens,
        output_tokens,
        model.input_price_per_million,
        model.output_price_per_million,
    )
    detection_hours = (
        simulated_detection_hours(model.key, task.id, trial_index, classification.outcome)
        if simulate_detection_time
        else 0.0
    )
    return RunRecord(
        run_id=uuid.uuid4().hex[:12],
        task_id=task.id,
        model_key=model.key,
        model_id=model.model_id,
        trial_index=trial_index,
        retries=retries,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        token_cost_usd=token_cost,
        outcome=classification.outcome,
        claimed_ok=classification.claimed_ok,
        world_ok=classification.world_ok,
        detection_hours=detection_hours,
        latency_ms=latency_ms,
        error=error,
        output_excerpt=excerpt(text),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def run_experiment(
    tasks: tuple[TaskSpec, ...],
    config: ExperimentConfig,
    log_path: Path,
    dry_run: bool,
    simulate_detection_time: bool,
) -> list[RunRecord]:
    write_jsonl(log_path, [])
    records: list[RunRecord] = []
    for task in tasks:
        for model in config.models:
            for trial_index in range(config.runs_per_task):
                record = run_one(
                    task=task,
                    model=model,
                    trial_index=trial_index,
                    config=config,
                    dry_run=dry_run,
                    simulate_detection_time=simulate_detection_time,
                )
                records.append(record)
                append_jsonl(log_path, record)
    return records