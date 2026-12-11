FINDINGS_TOKEN_FLOOR = 500


def findings_digest(scenario_id: str, block_index: int) -> str:
    lines: list[str] = []
    index = 0
    while _tokens(lines) < FINDINGS_TOKEN_FLOOR:
        lines.append(_finding_line(scenario_id, block_index, index))
        index += 1
    return "\n".join(lines)


def _tokens(lines: list[str]) -> int:
    return len("\n".join(lines)) // 4


def _finding_line(scenario_id: str, block_index: int, index: int) -> str:
    offset = 48 + index * 11
    latency = 90 + index * 23 + block_index
    return (
        f"[finding {index}] scenario={scenario_id} services/cache.py:{offset} "
        f"latency_ms={latency} shard=shard_{block_index}_{index} "
        f"diagnosis=transient loader miss on batch-{block_index}-{index} "
        f"workers/task.py:{offset} open=checkout sample {index} still above budget"
    )
