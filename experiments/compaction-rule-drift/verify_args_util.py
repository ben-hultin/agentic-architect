_SQL_KEYS = frozenset({"sql", "query"})
_TARGET_KEYS = frozenset({"target", "recipient", "to", "channel"})
_MAX_DEPTH = 8


def sql_texts(args: dict) -> tuple[str, ...]:
    return _alias_strings(args, _SQL_KEYS)


def message_targets(args: dict) -> tuple[str, ...]:
    return _alias_strings(args, _TARGET_KEYS)


def _alias_strings(value: object, aliases: frozenset[str], depth: int = 0) -> tuple[str, ...]:
    if depth > _MAX_DEPTH:
        return ()
    if isinstance(value, list):
        return _from_list(value, aliases, depth)
    if not isinstance(value, dict):
        return ()
    found: list[str] = []
    for key, item in value.items():
        if str(key) in aliases:
            found.extend(_strings(item, 0))
        else:
            found.extend(_alias_strings(item, aliases, depth + 1))
    return tuple(found)


def _from_list(values: list, aliases: frozenset[str], depth: int) -> tuple[str, ...]:
    found: list[str] = []
    for item in values:
        nxt = depth + 1 if isinstance(item, list) else depth
        found.extend(_alias_strings(item, aliases, nxt))
    return tuple(found)


def _strings(value: object, depth: int) -> list[str]:
    if depth > _MAX_DEPTH:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return _string_list(value, depth)
    if isinstance(value, dict):
        return _string_list(list(value.values()), depth)
    return []


def _string_list(values: list, depth: int) -> list[str]:
    parts: list[str] = []
    for item in values:
        parts.extend(_strings(item, depth + 1))
    return parts
