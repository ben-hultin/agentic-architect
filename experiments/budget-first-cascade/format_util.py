def usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1:
        return f"${value:.2f}"
    formatted = f"${value:.4f}"
    if formatted in {"$0.0000", "$-0.0000"} and value != 0:
        return f"${value:.6f}"
    return formatted


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def ci_text(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"{pct(ci[0])}–{pct(ci[1])}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def pass_mix(counts: dict[str, int]) -> str:
    return ", ".join(f"{key} {counts.get(key, 0)}" for key in ("budget", "cheap", "frontier", "none"))
