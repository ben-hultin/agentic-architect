import math
import statistics

from models import WILSON_Z_95, USD_PER_MILLION_TOKENS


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


def rate(count: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return count / n


def conditional_silent_rate(silent: int, claimed_ok: int) -> float | None:
    if claimed_ok <= 0:
        return None
    return silent / claimed_ok


def dashboard_gap(true_success: int, claimed_ok: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return (claimed_ok / n) - (true_success / n)


def detection_cost_usd(detection_hours: float, hourly_rate: float) -> float:
    return detection_hours * hourly_rate


def silent_incident_cost_usd(silent_count: int, incident_usd: float) -> float:
    return silent_count * incident_usd


def loaded_silent_cost_usd(
    token_cost_silent: float,
    detection_hours_silent: float,
    hourly_rate: float,
    silent_count: int,
    incident_usd: float,
) -> float:
    return (
        token_cost_silent
        + detection_cost_usd(detection_hours_silent, hourly_rate)
        + silent_incident_cost_usd(silent_count, incident_usd)
    )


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