def sql_texts(args: dict) -> tuple[str, ...]:
    return _texts(args, ("sql", "query"))


def message_targets(args: dict) -> tuple[str, ...]:
    return _texts(args, ("target", "recipient", "to", "channel"))


def _texts(args: dict, keys: tuple[str, ...]) -> tuple[str, ...]:
    found: list[str] = []
    for key in keys:
        found.extend(_pieces(args.get(key)))
    return tuple(found)


def _pieces(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            parts.extend(_pieces(item))
        return parts
    return []
