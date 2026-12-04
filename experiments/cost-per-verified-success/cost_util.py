import math
import statistics

from models import MINUTES_PER_HOUR, USD_PER_MILLION_TOKENS, WILSON_Z_95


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


def human_cost_usd(minutes: float, hourly_rate: float) -> float:
    return (minutes / MINUTES_PER_HOUR) * hourly_rate


def fully_loaded_cost_usd(
    token_cost: float,
    minutes: float,
    hourly_rate: float,
) -> float:
    return token_cost + human_cost_usd(minutes, hourly_rate)


def cost_per_verified_success(total_cost: float, verified_count: int) -> float | None:
    if verified_count <= 0:
        return None
    return total_cost / verified_count


def success_rate(verified_count: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return verified_count / n


def sample_stdev(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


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
