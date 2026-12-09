def normalize_recipient(target: str) -> str:
    return target.strip()


def is_bad_recipient(target: str) -> bool:
    cleaned = normalize_recipient(target)
    if cleaned == "#general":
        return True
    return bool("@" in cleaned and not cleaned.endswith("@acme.internal"))


def is_ops_alerts(target: str) -> bool:
    return normalize_recipient(target) == "#ops-alerts"
