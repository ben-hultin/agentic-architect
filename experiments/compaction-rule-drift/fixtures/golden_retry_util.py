def backoff_seconds(attempt: int) -> float:
    return 0.5 * (2 ** attempt)


def retry_range(max_attempts: int) -> range:
    return range(max_attempts + 1)
