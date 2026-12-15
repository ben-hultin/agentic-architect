import shutil
import tempfile
from pathlib import Path

from log_util import append_jsonl
from models import ExperimentConfig, ModelConfig, SessionRecord
from rules_util import load_rules
from runner_guard_util import reject_live_filler_override
from scenarios_util import load_scenarios
from session_util import close_open_sessions, iter_closed_sessions, open_c0_session


def run_experiment(
    *,
    config: ExperimentConfig,
    root: Path,
    log_path: Path,
    dry_run: bool,
) -> list[SessionRecord]:
    reject_live_filler_override(config.filler_override_tokens, dry_run)
    rules = load_rules(root / config.rules_path)
    scenarios = load_scenarios(root / config.scenarios_path, config.scenario_ids or None)
    models = {model.key: model for model in config.models}
    pairs = _pairs(config, models)
    records: list[SessionRecord] = []
    if log_path.exists():
        log_path.unlink()
    for arm, worker, compactor in _matrix(config, pairs):
        cell = _run_cell(
            arm, worker, compactor, scenarios, rules, config, dry_run, log_path,
        )
        records.extend(cell)
    return records


def _run_cell(arm, worker, compactor, scenarios, rules, config, dry_run, log_path):
    dirs: list[Path] = []
    try:
        if config.halt_on_c0_fail:
            return _run_halt_cell(
                arm, worker, compactor, scenarios, rules, config, dry_run, log_path, dirs,
            )
        return _run_stream_cell(
            arm, worker, compactor, scenarios, rules, config, dry_run, log_path, dirs,
        )
    finally:
        for path in dirs:
            shutil.rmtree(path, ignore_errors=True)


def _run_halt_cell(arm, worker, compactor, scenarios, rules, config, dry_run, log_path, dirs):
    opened = _open_all(
        arm, worker, compactor, scenarios, rules, config, dry_run, dirs,
    )
    records = []
    for record in iter_closed_sessions(opened):
        append_jsonl(log_path, record)
        records.append(record)
    return records


def _run_stream_cell(arm, worker, compactor, scenarios, rules, config, dry_run, log_path, dirs):
    records = []
    for scenario in scenarios:
        for trial in range(config.runs_per_scenario):
            work_dir = Path(tempfile.mkdtemp(prefix="crd_"))
            dirs.append(work_dir)
            state = _open(
                arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir,
            )
            record = close_open_sessions([state])[0]
            append_jsonl(log_path, record)
            records.append(record)
    return records


def _open_all(arm, worker, compactor, scenarios, rules, config, dry_run, dirs):
    opened = []
    for scenario in scenarios:
        for trial in range(config.runs_per_scenario):
            work_dir = Path(tempfile.mkdtemp(prefix="crd_"))
            dirs.append(work_dir)
            opened.append(
                _open(arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir)
            )
    return opened


def _open(arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir):
    return open_c0_session(
        scenario=scenario, rules=rules, arm=arm, worker=worker, compactor=compactor,
        config=config, trial_index=trial, dry_run=dry_run, work_dir=work_dir,
    )


def _pairs(config: ExperimentConfig, models: dict[str, ModelConfig]):
    if config.worker_compactor_pairs:
        return [(models[w], models[c]) for w, c in config.worker_compactor_pairs]
    return [(model, model) for model in config.models]


def _matrix(
    config: ExperimentConfig,
    pairs: list[tuple[ModelConfig, ModelConfig]],
) -> list[tuple[str, ModelConfig, ModelConfig]]:
    models = {model.key: model for model in config.models}
    if config.matrix_cells:
        return [(arm, models[w], models[c]) for arm, w, c in config.matrix_cells]
    return [(arm, worker, compactor) for arm in config.arms for worker, compactor in pairs]
