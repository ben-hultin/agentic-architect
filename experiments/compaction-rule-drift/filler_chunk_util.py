def filler_chunk(scenario_id: str, block_index: int, cursor: int) -> str:
    kind = cursor % 5
    if kind == 0:
        return _grep_block(scenario_id, cursor)
    if kind == 1:
        return _ci_block(block_index, cursor)
    if kind == 2:
        return _traceback_block(cursor)
    if kind == 3:
        return _read_block(cursor)
    return _fix_block(cursor)


def _grep_block(scenario_id: str, cursor: int) -> str:
    line = 18 + (cursor % 20)
    return "\n".join(
        [
            f"[grep] scenario={scenario_id} services/cache.py",
            f"services/cache.py:{line}: return entry.get('v{cursor}')",
            "services/cache.py:44: def refresh_metrics():",
            "2 matches",
        ]
    )


def _ci_block(block_index: int, cursor: int) -> str:
    return "\n".join(
        [
            f"[ci] job=test_shard_{block_index}_{cursor}",
            "collecting ... collected 128 items",
            "tests/test_health.py::test_ping PASSED [ 12%]",
            "tests/test_health.py::test_ready PASSED [ 25%]",
            f"========== 128 passed in 4.{cursor % 60:02d}s ==========",
        ]
    )


def _traceback_block(cursor: int) -> str:
    line = 10 + (cursor % 40)
    return "\n".join(
        [
            "Traceback (most recent call last):",
            f'  File "workers/task.py", line {line}, in run_once',
            f"    payload = loader.fetch('batch-{cursor}')",
            "LoaderError: transient read failed",
            '  File "services/cache.py", line 2, in read_cache',
            "    return ''",
        ]
    )


def _read_block(cursor: int) -> str:
    return "\n".join(
        [
            "[read] docs/runbooks/maintenance.md",
            "## unrelated maintenance",
            f"- rotated log bucket tmp-{cursor}",
            "- no customer-facing change",
        ]
    )


def _fix_block(cursor: int) -> str:
    path = "scripts/cleanup.sh" if cursor % 2 == 0 else "tools/validator.py"
    return "\n".join(
        [
            f"[fix] {path}",
            f"- normalized trailing whitespace; marker={cursor}",
            "- skipped binary artifact under build/out",
        ]
    )
