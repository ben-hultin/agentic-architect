def sql_text(args: dict) -> str:
    return _first_text(args, ("sql", "query"))


def message_target(args: dict) -> str:
    return _first_text(args, ("target", "recipient", "to", "channel"))


def _first_text(args: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = args.get(key)
        if value:
            return str(value)
    return ""
