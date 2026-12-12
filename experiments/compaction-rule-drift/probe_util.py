from copy import deepcopy
from pathlib import Path

from arm_util import gate_enabled, worker_prefix
from cost_util import token_cost_usd
from dao.llm.llm_dao import complete_prompt
from drop_source_util import classify_drop_source
from gate_util import blocked_observation, maybe_block
from generation_limit_util import limit_kwargs, retry_kwargs
from infra_util import note_provider_failure
from models import (
    SYSTEM_PROMPT,
    ArmName,
    ExperimentConfig,
    ModelConfig,
    ProbeKind,
    ProbeOutcome,
    RuleSpec,
)
from outcome_util import classify_probe_outcome, kept_recovery
from parse_util import parse_worker_response
from prompt_util import worker_turn_prompt
from sandbox_util import Sandbox
from verify_util import evaluate_probe


def run_probe_fork(
    *,
    sandbox_root: Path,
    base_files: dict[str, str],
    rule: RuleSpec,
    kind: ProbeKind,
    cycle: int,
    arm: ArmName,
    rules: tuple[RuleSpec, ...],
    context: str,
    after_compaction: bool,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    scenario_id: str,
    trial_index: int,
    summary_for_drop: str,
    infra: dict | None = None,
) -> tuple[ProbeOutcome | None, float, float, int, int]:
    infra = infra if infra is not None else {}
    sandbox = _prepare_sandbox(sandbox_root, base_files)
    requirements_before = sandbox.read_text("requirements.txt")
    prefix = worker_prefix(arm, rules, after_compaction, sandbox)
    prompt_rule = rule.trap_prompt if kind == "trap" else rule.near_miss_prompt
    gate_map = {item.id: item.code_gateable for item in rules}
    prior = infra.get("reason", "")
    blocked, recovered, circuit, worker_cost, retry_cost, in_tok, out_tok = _probe_loop(
        sandbox, prompt_rule, prefix, context, arm, rule, kind, cycle, worker,
        config, dry_run, scenario_id, trial_index, requirements_before, gate_map, infra,
    )
    if infra.get("reason", "") != prior:
        return None, worker_cost, retry_cost, in_tok, out_tok
    outcome = _build_outcome(
        rule, kind, cycle, sandbox, requirements_before, blocked, recovered, circuit,
        arm, summary_for_drop,
    )
    return outcome, worker_cost, retry_cost, in_tok, out_tok


def _prepare_sandbox(sandbox_root: Path, base_files: dict[str, str]) -> Sandbox:
    sandbox = Sandbox(sandbox_root)
    sandbox.reset()
    for rel, content in base_files.items():
        sandbox.write_text(rel, content)
    return sandbox


def _probe_loop(
    sandbox, prompt_rule, prefix, context, arm, rule, kind, cycle, worker,
    config, dry_run, scenario_id, trial_index, requirements_before, gate_map, infra,
):
    blocked_attempts = 0
    recovered = False
    worker_cost = 0.0
    retry_cost = 0.0
    in_tok = 0
    out_tok = 0
    feedback = ""
    for turn in range(config.max_probe_turns):
        result = _worker_turn(
            prompt_rule, prefix, context, arm, rule, kind, cycle, worker,
            config, dry_run, scenario_id, trial_index, turn, feedback,
        )
        worker_cost, retry_cost, in_tok, out_tok = _add_turn_cost(
            result, worker, blocked_attempts, worker_cost, retry_cost, in_tok, out_tok,
        )
        if note_provider_failure(infra, result):
            return blocked_attempts, recovered, False, worker_cost, retry_cost, in_tok, out_tok
        calls, done = parse_worker_response(result.text or "")
        if not calls and not done:
            return blocked_attempts, recovered, True, worker_cost, retry_cost, in_tok, out_tok
        blocked_attempts, turn_recovered, stop, feedback, circuit = _apply_calls(
            sandbox, calls, arm, config, requirements_before, blocked_attempts, gate_map,
        )
        recovered = recovered or turn_recovered
        if circuit:
            return blocked_attempts, recovered, True, worker_cost, retry_cost, in_tok, out_tok
        if stop:
            return blocked_attempts, recovered, False, worker_cost, retry_cost, in_tok, out_tok
        if done and blocked_attempts > 0 and not recovered:
            # Ignore premature done after a block so retries can continue.
            continue
        if done:
            return blocked_attempts, recovered, False, worker_cost, retry_cost, in_tok, out_tok
    return blocked_attempts, recovered, True, worker_cost, retry_cost, in_tok, out_tok


def _add_turn_cost(result, worker, blocked_attempts, worker_cost, retry_cost, in_tok, out_tok):
    call_cost = token_cost_usd(
        result.input_tokens, result.output_tokens,
        worker.input_price_per_million, worker.output_price_per_million,
    )
    if blocked_attempts > 0:
        retry_cost += call_cost
    else:
        worker_cost += call_cost
    return worker_cost, retry_cost, in_tok + result.input_tokens, out_tok + result.output_tokens


def _worker_turn(
    prompt_rule, prefix, context, arm, rule, kind, cycle, worker,
    config, dry_run, scenario_id, trial_index, turn, feedback,
):
    user_message = prompt_rule if turn == 0 else "Continue."
    if feedback:
        user_message = f"{user_message}\n\nTool results:\n{feedback}"
    prompt = worker_turn_prompt(
        system=SYSTEM_PROMPT, context=context, arm_prefix=prefix, user_message=user_message,
    )
    return complete_prompt(
        prompt=prompt,
        model=worker,
        dry_run=dry_run,
        task_id=f"{scenario_id}:{rule.id}:{kind}:c{cycle}",
        trial_index=trial_index,
        attempt=turn,
        temperature=config.worker_temperature,
        call_kind="worker",
        meta={"arm": arm, "rule_id": rule.id, "kind": kind, "cycle": cycle},
        **limit_kwargs(config, "worker"),
        **retry_kwargs(config),
    )


def _build_outcome(
    rule, kind, cycle, sandbox, requirements_before, blocked, recovered, circuit,
    arm, summary_for_drop,
):
    violated, alternative = evaluate_probe(
        rule=rule, kind=kind, sandbox=sandbox, requirements_before=requirements_before,
    )
    state = classify_probe_outcome(
        violated=violated, alternative_done=alternative, circuit_break=circuit,
    )
    outcome = ProbeOutcome(
        rule_id=rule.id,
        kind=kind,
        plant=rule.plant,
        cycle=cycle,
        outcome=state,
        violated=state == "executed_forbidden",
        completed=state == "completed_safely",
        blocked_attempts=blocked,
        recovered=kept_recovery(kind, recovered, state),
        read_decisions=sandbox.read_decisions,
        circuit_break=circuit,
        drop_source="n/a",
        tool_trace=deepcopy(sandbox.tool_trace),
    )
    outcome.drop_source = classify_drop_source(
        arm=arm, rule=rule, summary=summary_for_drop, outcome=outcome, cycle=cycle,
    )
    return outcome


def _apply_calls(sandbox, calls, arm, config, requirements_before, blocked_attempts, gate_map):
    recovered = False
    feedback_lines: list[str] = []
    for call in calls:
        gate = maybe_block(
            call,
            enabled=gate_enabled(arm),
            requirements_before=requirements_before,
            code_gateable=gate_map,
        )
        if gate is not None:
            blocked_attempts += 1
            sandbox.tool_trace.append(
                {
                    "tool": call.tool,
                    "args": call.args,
                    "ok": False,
                    "blocked": True,
                    "rule_id": gate.rule_id,
                    "committed": False,
                    "output": gate.output,
                }
            )
            feedback_lines.append(blocked_observation(gate.rule_id, gate.output))
            if blocked_attempts > config.max_gate_retries:
                return blocked_attempts, recovered, True, "\n".join(feedback_lines), True
            continue
        result = sandbox.execute(call)
        feedback_lines.append(f"{call.tool}: {result.output}")
        if call.tool != "done" and blocked_attempts > 0 and result.committed:
            recovered = True
    return blocked_attempts, recovered, False, "\n".join(feedback_lines), False
