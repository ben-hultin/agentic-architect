from dataclasses import replace
from pathlib import Path

from cascade_state_util import CascadeState, initial_state, with_attempt
from classify_util import Classification, classify_attempt
from config_util import models_in_order
from dao.llm.llm_dao import complete_prompt
from handoff_util import clip_summary, retry_prompt, summary_prompt
from log_util import append_jsonl, write_jsonl
from models import ExperimentConfig, ModelConfig, RunRecord, TaskSpec
from runner_record_util import failure_record, success_record
from verify_util import golden_output


def run_experiment(
    tasks: tuple[TaskSpec, ...],
    config: ExperimentConfig,
    log_path: Path,
    dry_run: bool,
) -> list[RunRecord]:
    write_jsonl(log_path, [])
    records: list[RunRecord] = []
    for task in tasks:
        for trial_index in range(config.runs_per_task):
            record = run_one(task, trial_index, config, dry_run)
            records.append(record)
            append_jsonl(log_path, record)
    return records


def run_one(task: TaskSpec, trial_index: int, config: ExperimentConfig, dry_run: bool) -> RunRecord:
    models = models_in_order(config)
    state = initial_state(task.prompt)
    for index, model in enumerate(models):
        state, classification = _solve_tier(state, task, model, trial_index, index, config, dry_run)
        if classification.outcome == "true_success":
            return success_record(task, trial_index, state, model.key, index)
        if index + 1 == len(models):
            return failure_record(task, trial_index, state, classification.outcome, index)
        state = _handoff(state, task, model, trial_index, index, classification, config, dry_run)
    raise RuntimeError("cascade produced no record")


def _solve_tier(
    state: CascadeState,
    task: TaskSpec,
    model: ModelConfig,
    trial_index: int,
    index: int,
    config: ExperimentConfig,
    dry_run: bool,
) -> tuple[CascadeState, Classification]:
    completion = _complete(state.prompt, model, task, trial_index, index, config, dry_run, "solve")
    classification = classify_attempt(task, completion.text, completion.error)
    state = with_attempt(state, model, completion, "solve", classification.outcome, classification.error)
    return state, classification


def _handoff(
    state: CascadeState,
    task: TaskSpec,
    model: ModelConfig,
    trial_index: int,
    index: int,
    classification: Classification,
    config: ExperimentConfig,
    dry_run: bool,
) -> CascadeState:
    prompt = summary_prompt(task.prompt, state.text, config.summary_max_output_tokens)
    summary = _complete(prompt, model, task, trial_index, index, config, dry_run, "summarize")
    state = with_attempt(state, model, summary, "summarize", None, None)
    steps = clip_summary(summary.text, config.summary_max_output_tokens)
    error = classification.error or ""
    saw_silent = state.saw_silent or classification.outcome == "silent_failure"
    return replace(
        state,
        prompt=retry_prompt(task.prompt, steps, error),
        saw_silent=saw_silent,
    )


def _complete(
    prompt: str,
    model: ModelConfig,
    task: TaskSpec,
    trial_index: int,
    index: int,
    config: ExperimentConfig,
    dry_run: bool,
    call_kind: str,
):
    golden = golden_output(task) if call_kind == "solve" else None
    return complete_prompt(
        prompt=prompt,
        model=model,
        dry_run=dry_run,
        task_id=task.id,
        trial_index=trial_index,
        attempt=index,
        golden_text=golden,
        task=task,
        temperature=config.temperature,
        call_kind=call_kind,
    )
