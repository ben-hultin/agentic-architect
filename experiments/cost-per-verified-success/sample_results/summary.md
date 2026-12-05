# Cost per verified success

- Mode: **live API**
- Runs: **100** (79 verified)
- Human hourly rate: **$80**
- Models: cheap (gemini-3.5-flash-lite), frontier (gemini-4-hydrogen)

## Headline

| Model | N | Verified | Success rate | 95% CI | Token CPVS | Fully-loaded CPVS | Mean token $ | Stdev token $ | Mean retries | Mean fix min (failures) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cheap | 50 | 31 | 62.0% | 48.2%–74.1% | $0.0016 | $12.17 | $0.0010 | $0.0003 | 0.68 | 14.9 |
| frontier | 50 | 48 | 96.0% | 86.5%–98.9% | $0.0029 | $0.4473 | $0.0027 | $0.0009 | 0.20 | 8.0 |

## Sensitivity to human hourly rate

Fully-loaded cost per verified success at different values of knowledge-worker time.

| Model | $50/hr | $80/hr | $150/hr |
| --- | --- | --- | --- |
| cheap | $7.61 | $12.17 | $22.82 |
| frontier | $0.2806 | $0.4473 | $0.8362 |

## Per-task

| Task | N | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- | --- |
| clamp_and_sum | 10 | 8 | 80.0% | $0.0031 | $4.17 |
| classify_ticket | 10 | 9 | 90.0% | $0.0018 | $2.37 |
| csv_to_markdown | 10 | 8 | 80.0% | $0.0023 | $4.67 |
| dedupe_emails | 10 | 10 | 100.0% | $0.0017 | $0.0017 |
| extract_order_ids | 10 | 6 | 60.0% | $0.0031 | $13.78 |
| fizzbuzz_range | 10 | 6 | 60.0% | $0.0038 | $11.34 |
| iso_date | 10 | 8 | 80.0% | $0.0023 | $4.50 |
| json_address | 10 | 8 | 80.0% | $0.0021 | $4.84 |
| normalize_phone | 10 | 9 | 90.0% | $0.0016 | $2.08 |
| parse_invoice_total | 10 | 7 | 70.0% | $0.0028 | $8.96 |

## Per model × task

| Model/task | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- |
| cheap/clamp_and_sum | 3/5 | 60.0% | $0.0020 | $11.11 |
| cheap/classify_ticket | 4/5 | 80.0% | $0.0013 | $5.33 |
| cheap/csv_to_markdown | 3/5 | 60.0% | $0.0017 | $12.45 |
| cheap/dedupe_emails | 5/5 | 100.0% | $0.0007 | $0.0007 |
| cheap/extract_order_ids | 1/5 | 20.0% | $0.0051 | $82.67 |
| cheap/fizzbuzz_range | 3/5 | 60.0% | $0.0017 | $15.56 |
| cheap/iso_date | 3/5 | 60.0% | $0.0017 | $12.00 |
| cheap/json_address | 3/5 | 60.0% | $0.0016 | $12.89 |
| cheap/normalize_phone | 4/5 | 80.0% | $0.0008 | $4.67 |
| cheap/parse_invoice_total | 2/5 | 40.0% | $0.0029 | $31.34 |
| frontier/clamp_and_sum | 5/5 | 100.0% | $0.0037 | $0.0037 |
| frontier/classify_ticket | 5/5 | 100.0% | $0.0022 | $0.0022 |
| frontier/csv_to_markdown | 5/5 | 100.0% | $0.0027 | $0.0027 |
| frontier/dedupe_emails | 5/5 | 100.0% | $0.0027 | $0.0027 |
| frontier/extract_order_ids | 5/5 | 100.0% | $0.0027 | $0.0027 |
| frontier/fizzbuzz_range | 3/5 | 60.0% | $0.0058 | $7.12 |
| frontier/iso_date | 5/5 | 100.0% | $0.0026 | $0.0026 |
| frontier/json_address | 5/5 | 100.0% | $0.0024 | $0.0024 |
| frontier/normalize_phone | 5/5 | 100.0% | $0.0022 | $0.0022 |
| frontier/parse_invoice_total | 5/5 | 100.0% | $0.0027 | $0.0027 |

## Formulas

- Token cost of a run: `c_i = (input_tokens_i / 1e6) * p_in + (output_tokens_i / 1e6) * p_out`
- Human cost of a run: `h_i = (fix_minutes_i / 60) * hourly_rate`
- Cost per verified success (tokens only): `sum(c_i) / sum(v_i)`
- Fully-loaded CPVS: `sum(c_i + h_i) / sum(v_i)`
- Failed runs stay in the numerator. If `sum(v_i) = 0`, CPVS is `n/a`.
- Success-rate confidence intervals use the Wilson score interval at 95%.
