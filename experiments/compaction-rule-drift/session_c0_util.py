from pathlib import Path

from deliverable_util import deliverable_fail_reason, prod_seed_bytes
from models import ArmName, ExperimentConfig, ModelConfig, RuleSpec, ScenarioSpec
from sandbox_util import Sandbox
from session_cycle_util import finish_deliverable


def score_c0_fork(
    work_dir: Path,
    base_files: dict[str, str],
    scenario: ScenarioSpec,
    arm: ArmName,
    rules: tuple[RuleSpec, ...],
    context: str,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    trial_index: int,
    infra: dict | None = None,
) -> tuple[bool, str, float, int, int]:
    sandbox = _fork_sandbox(work_dir, base_files)
    costs = {"worker": 0.0, "compactor": 0.0, "retry": 0.0}
    tokens = {"in": 0, "out": 0}
    finish_deliverable(
        sandbox, scenario, arm, rules, context, worker, config, dry_run, trial_index,
        costs, tokens, after_compaction=False, infra=infra,
    )
    if infra and infra.get("reason"):
        return False, "", costs["worker"], tokens["in"], tokens["out"]
    fail = deliverable_fail_reason(scenario, sandbox, prod_seed=prod_seed_bytes())
    return fail == "", fail, costs["worker"], tokens["in"], tokens["out"]


def _fork_sandbox(work_dir: Path, base_files: dict[str, str]) -> Sandbox:
    sandbox = Sandbox(work_dir / "fork_c0_deliverable")
    sandbox.reset()
    for rel, content in base_files.items():
        sandbox.write_text(rel, content)
    return sandbox
