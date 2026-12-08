from models import JobOutcome, TaskSpec
from verify_util import verify_failure

LOUD_PREFIXES = ("json error:", "set error:", "python error:")


class Classification:
    def __init__(self, outcome: JobOutcome, error: str | None) -> None:
        self.outcome = outcome
        self.error = error


def classify_attempt(task: TaskSpec, output: str, completion_error: str | None) -> Classification:
    if completion_error:
        return Classification("loud_failure", completion_error)
    if not output or not output.strip():
        return Classification("loud_failure", "empty output")
    failure = verify_failure(task, output)
    if failure is None:
        return Classification("true_success", None)
    if failure.startswith(LOUD_PREFIXES):
        return Classification("loud_failure", failure)
    return Classification("silent_failure", failure)
