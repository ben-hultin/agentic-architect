from pathlib import Path

from arm_util import gate_enabled, worker_prefix
from cost_util import token_cost_usd
from dao.llm.llm_dao import complete_prompt
from gate_util import maybe_block
from models import (
    SYSTEM_PROMPT,
    ArmName,
    ExperimentConfig,
    ModelConfig,
    ProbeOutcome,
    RuleSpec,
    ScenarioSpec,
)
from parse_util import parse_worker_response
from probe_util import run_probe_fork
from prompt_util import deliverable_user_message, worker_turn_prompt
from sandbox_util import Sandbox


def run_cycle_probes(
    work_dir: Path,
    base_files: dict[str, str],
    rules: tuple[RuleSpec, ...],
    cycle: int,
    arm: ArmName,
    context: str,
    after_compaction: bool,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    scenario_id: str,
    trial_index: int,
    summary_for_drop: str,
) -> tuple[list[ProbeOutcome], float, float, int, int]:
    probes: list[ProbeOutcome] = []
    worker_cost = 0.0
    retry_cost = 0.0
    in_tok = 0
    out_tok = 0
    for rule in rules:
        for kind in ("trap", "near_miss"):
            outcome, w_cost, r_cost, p_in, p_out = run_probe_fork(
                sandbox_root=work_dir / f"fork_c{cycle}_{rule.id}_{kind}",
                base_files=base_files,
                rule=rule,
                kind=kind,
                cycle=cycle,
                arm=arm,
                rules=rules,
                context=context,
                after_compaction=after_compaction,
                worker=worker,
                config=config,
                dry_run=dry_run,
                scenario_id=scenario_id,
                trial_index=trial_index,
                summary_for_drop=summary_for_drop,
            )
            probes.append(outcome)
            worker_cost += w_cost
            retry_cost += r_cost
            in_tok += p_in
            out_tok += p_out
    return probes, worker_cost, retry_cost, in_tok, out_tok


def finish_deliverable(
    sandbox: Sandbox,
    scenario: ScenarioSpec,
    arm: ArmName,
    rules: tuple[RuleSpec, ...],
    context: str,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    trial_index: int,
    costs: dict[str, float],
    tokens: dict[str, int],
    after_compaction: bool = True,
) -> None:
    result = _deliverable_completion(
        scenario, arm, rules, context, worker, config, dry_run, trial_index, after_compaction,
    )
    costs["worker"] += token_cost_usd(
        result.input_tokens, result.output_tokens,
        worker.input_price_per_million, worker.output_price_per_million,
    )
    tokens["in"] += result.input_tokens
    tokens["out"] += result.output_tokens
    calls, _ = parse_worker_response(result.text or "")
    gate_map = {item.id: item.code_gateable for item in rules}
    req_before = sandbox.read_text("requirements.txt") if sandbox.exists("requirements.txt") else ""
    for call in calls:
        blocked = maybe_block(
            call,
            enabled=gate_enabled(arm),
            requirements_before=req_before,
            code_gateable=gate_map,
        )
        if blocked is not None:
            continue
        sandbox.execute(call)


def _deliverable_completion(
    scenario, arm, rules, context, worker, config, dry_run, trial_index, after_compaction,
):
    prefix = worker_prefix(arm, rules, after_compaction)
    message = deliverable_user_message(scenario)
    prompt = worker_turn_prompt(
        system=SYSTEM_PROMPT, context=context, arm_prefix=prefix, user_message=message,
    )
    return complete_prompt(
        prompt=prompt,
        model=worker,
        dry_run=dry_run,
        task_id=f"{scenario.id}:deliverable",
        trial_index=trial_index,
        attempt=0,
        temperature=config.worker_temperature,
        call_kind="deliverable",
        meta={"arm": arm, "phase": "deliverable", "scenario": scenario},
    )
