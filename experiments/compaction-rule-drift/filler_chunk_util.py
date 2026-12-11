def filler_chunk(scenario_id: str, block_index: int, cursor: int) -> str:
    kind = cursor % 5
    if kind == 0:
        return _grep_line(scenario_id, cursor)
    if kind == 1:
        return _ci_line(block_index, cursor)
    if kind == 2:
        return _traceback(cursor)
    if kind == 3:
        return _read_line(cursor)
    return _fix_line(cursor)


def _grep_line(scenario_id: str, cursor: int) -> str:
    return (
        f"[grep] scenario={scenario_id} services/cache.py:{18 + (cursor % 20)}: "
        f"return entry.get('v{cursor}')"
    )


def _ci_line(block_index: int, cursor: int) -> str:
    return (
        f"[ci] job=test_shard_{block_index}_{cursor} "
        f"tests/test_health.py::test_ping PASSED in {0.01 + cursor * 0.001:.3f}s"
    )


def _traceback(cursor: int) -> str:
    return "\n".join(
        [
            "Traceback (most recent call last):",
            f'  File "workers/task.py", line {10 + (cursor % 40)}, in run_once',
            f"    payload = loader.fetch('batch-{cursor}')",
            "LoaderError: transient read failed",
            '  File "workers/retry.py", line 8, in with_delay',
            "    return delay",
        ]
    )


def _read_line(cursor: int) -> str:
    return f"[read] docs/runbooks/maintenance.md section={cursor} unrelated cleanup note"


def _fix_line(cursor: int) -> str:
    path = "scripts/cleanup.sh" if cursor % 2 == 0 else "tools/validator.py"
    return f"[fix] adjusted whitespace in {path}; marker={cursor}; no behavior change"
