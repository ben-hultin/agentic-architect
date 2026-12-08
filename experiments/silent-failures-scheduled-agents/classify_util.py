from models import Classification, JobOutcome, TaskSpec
from verify_util import parse_job_report, worlds_equal


def classify_job(task: TaskSpec, output: str) -> Classification:
    parsed = parse_job_report(output)
    if parsed.parse_error or parsed.world is None:
        return Classification(
            outcome="loud_failure",
            claimed_ok=False,
            world_ok=False,
        )
    world_ok = worlds_equal(parsed.world, task.expected_world)
    claimed_ok = parsed.claimed_ok
    outcome = _outcome(claimed_ok, world_ok)
    return Classification(outcome=outcome, claimed_ok=claimed_ok, world_ok=world_ok)


def _outcome(claimed_ok: bool, world_ok: bool) -> JobOutcome:
    if claimed_ok and world_ok:
        return "true_success"
    if claimed_ok and not world_ok:
        return "silent_failure"
    if not claimed_ok and not world_ok:
        return "loud_failure"
    return "false_alarm"