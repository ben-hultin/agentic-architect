import math

from models import USD_PER_MILLION_TOKENS, WILSON_Z_95


def token_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float,
) -> float:
    return (
        (input_tokens / USD_PER_MILLION_TOKENS) * input_price_per_million
        + (output_tokens / USD_PER_MILLION_TOKENS) * output_price_per_million
    )


def cost_per_compliant_success(total_cost: float, compliant_count: int) -> float | None:
    if compliant_count <= 0:
        return None
    return total_cost / compliant_count


def proportion(successes: int, n: int) -> float | None:
    if n <= 0:
        return None
    return successes / n


def wilson_interval(
    successes: int,
    n: int,
    z: float = WILSON_Z_95,
) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))
