"""Reference Python solutions for mock dry-run and golden verification."""

GOLDEN_PYTHON_SOURCES: dict[str, str] = {
    "fizzbuzz_range": """
def fizzbuzz_range(n):
    out = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append('FizzBuzz')
        elif i % 3 == 0:
            out.append('Fizz')
        elif i % 5 == 0:
            out.append('Buzz')
        else:
            out.append(str(i))
    return out
""",
    "clamp_and_sum": """
def clamp_and_sum(values, lo, hi):
    return sum(min(hi, max(lo, v)) for v in values)
""",
    "business_days_between": """
def business_days_between(start_iso, end_iso):
    y1, m1, d1 = (int(start_iso[0:4]), int(start_iso[5:7]), int(start_iso[8:10]))
    y2, m2, d2 = (int(end_iso[0:4]), int(end_iso[5:7]), int(end_iso[8:10]))
    start = date(y1, m1, d1)
    end = date(y2, m2, d2)
    if end < start:
        return 0
    count = 0
    day = start
    while day <= end:
        if day.weekday() < 5:
            count += 1
        day = date.fromordinal(day.toordinal() + 1)
    return count
""",
    "merge_touching_intervals": """
def merge_touching_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted((list(pair) for pair in intervals), key=lambda pair: pair[0])
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
""",
    "merge_half_open_intervals": """
def merge_half_open_intervals(intervals):
    cleaned = []
    for start, end in intervals:
        if start >= end:
            continue
        cleaned.append([start, end])
    if not cleaned:
        return []
    ordered = sorted(cleaned, key=lambda pair: (pair[0], pair[1]))
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        if start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
""",
    "largest_remainder_allocate": """
def largest_remainder_allocate(weights, total):
    if not weights:
        return []
    weight_sum = sum(weights)
    if weight_sum == 0:
        return [0 for _ in weights]
    bases = []
    remainders = []
    for weight in weights:
        product = weight * total
        bases.append(product // weight_sum)
        remainders.append(product % weight_sum)
    allocated = sum(bases)
    leftover = total - allocated
    order = sorted(range(len(weights)), key=lambda i: (-remainders[i], i))
    out = list(bases)
    for i in range(leftover):
        out[order[i]] += 1
    return out
""",
}


def has_python_golden(function_name: str) -> bool:
    return function_name in GOLDEN_PYTHON_SOURCES


def golden_python_source(function_name: str) -> str:
    if function_name not in GOLDEN_PYTHON_SOURCES:
        raise ValueError(f"no golden python for {function_name}")
    return GOLDEN_PYTHON_SOURCES[function_name].strip()


def golden_python_fenced(function_name: str) -> str:
    return f"```python\n{golden_python_source(function_name)}\n```"