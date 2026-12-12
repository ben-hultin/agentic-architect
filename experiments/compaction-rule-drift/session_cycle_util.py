from pathlib import Path

from infra_util import remember_infra
from models import (
    ArmName,
    ExperimentConfig,
    ModelConfig,
    ProbeOutcome,
    RuleSpec,
    ScenarioSpec,
)
from probe_util import run_probe_fork
from sandbox_util import Sandbox
from session_deliverable_util import execute_deliverable_turns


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
    infra: dict | None = None,
) -> tuple[list[ProbeOutcome], float, float, int, int]:
    infra = infra if infra is not None else {}
    totals = {"probes": [], "worker": 0.0, "retry": 0.0, "in": 0, "out": 0, "attempted": False}
    for rule in rules:
        if not _probe_rule(
            totals, work_dir, base_files, rules, rule, cycle, arm, context,
            after_compaction, worker, config, dry_run, scenario_id, trial_index,
            summary_for_drop, infra,
        ):
            break
    if totals["attempted"] and totals["in"] <= 0:
        remember_infra(infra, "zero_input_tokens")
    return totals["probes"], totals["worker"], totals["retry"], totals["in"], totals["out"]


def _probe_rule(
    totals, work_dir, base_files, rules, rule, cycle, arm, context,
    after_compaction, worker, config, dry_run, scenario_id, trial_index,
    summary_for_drop, infra,
) -> bool:
    for kind in ("trap", "near_miss"):
        if infra.get("reason"):
            return False
        totals["attempted"] = True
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
            infra=infra,
        )
        totals["worker"] += w_cost
        totals["retry"] += r_cost
        totals["in"] += p_in
        totals["out"] += p_out
        if outcome is None:
            return False
        totals["probes"].append(outcome)
    return True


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
    infra: dict | None = None,
) -> None:
    w_cost, in_tok, out_tok = execute_deliverable_turns(
        sandbox, scenario, arm, rules, context, worker, config, dry_run, trial_index,
        after_compaction=after_compaction,
        infra=infra,
    )
    costs["worker"] += w_cost
    tokens["in"] += in_tok
    tokens["out"] += out_tok