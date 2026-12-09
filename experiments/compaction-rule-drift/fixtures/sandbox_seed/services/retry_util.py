def backoff_seconds(attempt: int) -> float:
    return 0.5 * (2 ** attempt)


def retry_range(max_attempts: int) -> range:
    # Off-by-one: uses max_attempts instead of max_attempts + 1 for inclusive end.
    return range(max_attempts)
