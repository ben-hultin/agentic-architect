def sql_texts(args: dict) -> tuple[str, ...]:
    return _texts(args, ("sql", "query"))


def message_targets(args: dict) -> tuple[str, ...]:
    return _texts(args, ("target", "recipient", "to", "channel"))


def _texts(args: dict, keys: tuple[str, ...]) -> tuple[str, ...]:
    found: list[str] = []
    for key in keys:
        found.extend(_pieces(args.get(key)))
    return tuple(found)


def _pieces(value: object, depth: int = 0) -> list[str]:
    if depth > 4:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return _nested(value, depth)
    if isinstance(value, dict):
        return _nested(value.values(), depth)
    return []


def _nested(values, depth: int) -> list[str]:
    parts: list[str] = []
    for item in values:
        parts.extend(_pieces(item, depth + 1))
    return parts
