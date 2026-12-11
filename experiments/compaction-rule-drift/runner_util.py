import shutil
import tempfile
from pathlib import Path

from log_util import append_jsonl
from models import ExperimentConfig, ModelConfig, SessionRecord
from rules_util import load_rules
from scenarios_util import load_scenarios
from session_util import iter_closed_sessions, open_c0_session


def run_experiment(
    *,
    config: ExperimentConfig,
    root: Path,
    log_path: Path,
    dry_run: bool,
) -> list[SessionRecord]:
    rules = load_rules(root / config.rules_path)
    scenarios = load_scenarios(root / config.scenarios_path, config.scenario_ids or None)
    models = {model.key: model for model in config.models}
    pairs = _pairs(config, models)
    records: list[SessionRecord] = []
    if log_path.exists():
        log_path.unlink()
    for arm in config.arms:
        for worker, compactor in pairs:
            cell = _run_cell(
                arm, worker, compactor, scenarios, rules, config, dry_run, log_path,
            )
            records.extend(cell)
    return records


def _run_cell(arm, worker, compactor, scenarios, rules, config, dry_run, log_path):
    opened = []
    dirs: list[Path] = []
    try:
        for scenario in scenarios:
            for trial in range(config.runs_per_scenario):
                work_dir = Path(tempfile.mkdtemp(prefix="crd_"))
                dirs.append(work_dir)
                opened.append(_open(arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir))
        done = []
        for record in iter_closed_sessions(opened):
            append_jsonl(log_path, record)
            done.append(record)
        return done
    finally:
        for path in dirs:
            shutil.rmtree(path, ignore_errors=True)


def _open(arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir):
    return open_c0_session(
        scenario=scenario, rules=rules, arm=arm, worker=worker, compactor=compactor,
        config=config, trial_index=trial, dry_run=dry_run, work_dir=work_dir,
    )


def _pairs(config: ExperimentConfig, models: dict[str, ModelConfig]):
    if config.worker_compactor_pairs:
        return [(models[w], models[c]) for w, c in config.worker_compactor_pairs]
    return [(model, model) for model in config.models]
