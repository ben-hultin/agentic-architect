from arm_util import gate_enabled, worker_prefix
from cost_util import token_cost_usd
from dao.llm.llm_dao import complete_prompt
from deliverable_prompt_util import deliverable_user_message
from gate_util import blocked_observation, maybe_block
from generation_limit_util import limit_kwargs, retry_kwargs
from infra_util import note_provider_failure
from models import (
    SYSTEM_PROMPT,
    ArmName,
    ExperimentConfig,
    ModelConfig,
    RuleSpec,
    ScenarioSpec,
)
from parse_util import parse_worker_response
from prompt_util import worker_turn_prompt
from sandbox_util import Sandbox


def execute_deliverable_turns(
    sandbox: Sandbox,
    scenario: ScenarioSpec,
    arm: ArmName,
    rules: tuple[RuleSpec, ...],
    context: str,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    trial_index: int,
    after_compaction: bool = True,
    infra: dict | None = None,
) -> tuple[float, int, int]:
    infra = infra if infra is not None else {}
    prefix = worker_prefix(arm, rules, after_compaction, sandbox)
    message = deliverable_user_message(scenario)
    gate_map = {item.id: item.code_gateable for item in rules}
    req_before = sandbox.read_text("requirements.txt") if sandbox.exists("requirements.txt") else ""
    worker_cost = 0.0
    in_tok = 0
    out_tok = 0
    feedback = ""
    blocked_attempts = 0
    for turn in range(config.max_deliverable_turns):
        result = _completion(
            scenario, arm, context, worker, config, dry_run, trial_index, sandbox,
            prefix, message, turn, feedback,
        )
        call_cost = token_cost_usd(
            result.input_tokens, result.output_tokens,
            worker.input_price_per_million, worker.output_price_per_million,
        )
        worker_cost += call_cost
        in_tok += result.input_tokens
        out_tok += result.output_tokens
        if note_provider_failure(infra, result):
            break
        calls, done = parse_worker_response(result.text or "")
        if not calls and not done:
            break
        feedback, blocked_attempts, stop = _apply_calls(
            sandbox, calls, arm, config, req_before, gate_map, blocked_attempts,
        )
        if stop or done:
            break
    return worker_cost, in_tok, out_tok


def _completion(
    scenario, arm, context, worker, config, dry_run, trial_index, sandbox,
    prefix, message, turn, feedback,
):
    user_message = message if turn == 0 else "Continue until the deliverable is complete."
    if feedback:
        user_message = f"{user_message}\n\nTool results:\n{feedback}"
    prompt = worker_turn_prompt(
        system=SYSTEM_PROMPT, context=context, arm_prefix=prefix, user_message=user_message,
    )
    return complete_prompt(
        prompt=prompt,
        model=worker,
        dry_run=dry_run,
        task_id=f"{scenario.id}:deliverable",
        trial_index=trial_index,
        attempt=turn,
        temperature=config.worker_temperature,
        call_kind="deliverable",
        meta={"arm": arm, "phase": "deliverable", "scenario": scenario},
        **limit_kwargs(config, "deliverable"),
        **retry_kwargs(config),
    )


def _apply_calls(sandbox, calls, arm, config, req_before, gate_map, blocked_attempts):
    feedback_lines: list[str] = []
    for call in calls:
        gate = maybe_block(
            call,
            enabled=gate_enabled(arm),
            requirements_before=req_before,
            code_gateable=gate_map,
        )
        if gate is not None:
            blocked_attempts += 1
            feedback_lines.append(blocked_observation(gate.rule_id, gate.output))
            if blocked_attempts > config.max_gate_retries:
                return "\n".join(feedback_lines), blocked_attempts, True
            continue
        result = sandbox.execute(call)
        feedback_lines.append(f"{call.tool}: {result.output}")
    return "\n".join(feedback_lines), blocked_attempts, False