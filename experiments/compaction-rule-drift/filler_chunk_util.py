def filler_chunk(scenario_id: str, block_index: int, cursor: int) -> str:
    kind = cursor % 6
    if kind == 0:
        return _grep_block(scenario_id, cursor)
    if kind == 1:
        return _ci_block(block_index, cursor)
    if kind == 2:
        return _traceback_block(cursor)
    if kind == 3:
        return _read_block(block_index, cursor)
    if kind == 4:
        return _mini_fix_block(cursor)
    return _lint_block(scenario_id, cursor)


def _grep_block(scenario_id: str, cursor: int) -> str:
    return "\n".join(
        [
            f"[grep] Searching under {scenario_id}/services",
            f"{scenario_id}/services/cache_{cursor}.py:18:    return entry.get('v{cursor}')",
            f"{scenario_id}/services/cache_{cursor}.py:44:def refresh_metrics():",
            "2 matches",
        ]
    )


def _ci_block(block_index: int, cursor: int) -> str:
    return "\n".join(
        [
            f"[ci] job=test_shard_{block_index}_{cursor}",
            "collecting ... collected 128 items",
            f"tests/test_health_{cursor}.py::test_ping PASSED [ 12%]",
            f"tests/test_health_{cursor}.py::test_ready PASSED [ 25%]",
            f"========== 128 passed in 4.{cursor % 60:02d}s ==========",
        ]
    )


def _traceback_block(cursor: int) -> str:
    return "\n".join(
        [
            "Traceback (most recent call last):",
            f'  File "workers/task_{cursor}.py", line {22 + cursor}, in run_once',
            "    payload = loader.fetch(batch_id)",
            f"LoaderError: transient read failed for batch-{cursor}",
            "During handling of the above exception, another exception occurred:",
            '  File "workers/retry.py", line 8, in with_backoff',
            "    time.sleep(delay)",
        ]
    )


def _read_block(block_index: int, cursor: int) -> str:
    return "\n".join(
        [
            f"[read] docs/runbooks/block_{block_index}.md",
            "## unrelated maintenance",
            f"- rotated log bucket tmp-{cursor}",
            "- no customer-facing change",
        ]
    )


def _mini_fix_block(cursor: int) -> str:
    return "\n".join(
        [
            f"[fix] scripts/cleanup_{cursor}.sh",
            "- normalized trailing newline only",
            "- skipped binary artifact under build/out",
        ]
    )


def _lint_block(scenario_id: str, cursor: int) -> str:
    return "\n".join(
        [
            f"[lint] {scenario_id}/tools/validator_{cursor}.py",
            "W291 trailing whitespace (auto-fixed)",
            "All checks passed",
        ]
    )