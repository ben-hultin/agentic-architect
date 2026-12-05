# Cost per verified success

- Mode: **dry-run / mock (not live API data)**
- Runs: **150** (103 verified)
- Human hourly rate: **$80**
- Models: budget (gemini-3.1-flash-lite), cheap (gemini-3.6-flash), frontier (gemini-4-hydrogen)

## Headline

| Model | N | Verified | Success rate | 95% CI | Token CPVS | Fully-loaded CPVS | Mean token $ | Stdev token $ | Mean retries | Mean fix min (failures) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | 50 | 24 | 48.0% | 34.8%–61.5% | $0.0013 | $26.39 | $0.0006 | $0.0001 | 0.76 | 18.3 |
| cheap | 50 | 31 | 62.0% | 48.2%–74.1% | $0.0022 | $12.17 | $0.0014 | $0.0004 | 0.68 | 14.9 |
| frontier | 50 | 48 | 96.0% | 86.5%–98.9% | $0.0029 | $0.4473 | $0.0027 | $0.0009 | 0.20 | 8.0 |

## Sensitivity to human hourly rate

Fully-loaded cost per verified success at different values of knowledge-worker time.

| Model | $50/hr | $80/hr | $150/hr |
| --- | --- | --- | --- |
| budget | $16.49 | $26.39 | $49.48 |
| cheap | $7.61 | $12.17 | $22.82 |
| frontier | $0.2806 | $0.4473 | $0.8362 |

## Per-task

| Task | N | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- | --- |
| clamp_and_sum | 15 | 10 | 66.7% | $0.0031 | $10.80 |
| classify_ticket | 15 | 11 | 73.3% | $0.0019 | $9.09 |
| csv_to_markdown | 15 | 11 | 73.3% | $0.0022 | $8.12 |
| dedupe_emails | 15 | 12 | 80.0% | $0.0018 | $6.11 |
| extract_order_ids | 15 | 8 | 53.3% | $0.0030 | $18.84 |
| fizzbuzz_range | 15 | 10 | 66.7% | $0.0027 | $9.60 |
| iso_date | 15 | 11 | 73.3% | $0.0021 | $7.40 |
| json_address | 15 | 11 | 73.3% | $0.0019 | $8.12 |
| normalize_phone | 15 | 12 | 80.0% | $0.0016 | $5.67 |
| parse_invoice_total | 15 | 7 | 46.7% | $0.0036 | $25.15 |

## Per model × task

| Model/task | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- |
| budget/clamp_and_sum | 2/5 | 40.0% | $0.0019 | $37.34 |
| budget/classify_ticket | 2/5 | 40.0% | $0.0016 | $39.33 |
| budget/csv_to_markdown | 3/5 | 60.0% | $0.0012 | $17.33 |
| budget/dedupe_emails | 2/5 | 40.0% | $0.0018 | $36.67 |
| budget/extract_order_ids | 2/5 | 40.0% | $0.0014 | $34.00 |
| budget/fizzbuzz_range | 4/5 | 80.0% | $0.0007 | $7.00 |
| budget/iso_date | 3/5 | 60.0% | $0.0009 | $15.11 |
| budget/json_address | 3/5 | 60.0% | $0.0009 | $16.89 |
| budget/normalize_phone | 3/5 | 60.0% | $0.0012 | $16.45 |
| budget/parse_invoice_total | 0/5 | 0.0% | n/a | n/a |
| cheap/clamp_and_sum | 3/5 | 60.0% | $0.0028 | $11.11 |
| cheap/classify_ticket | 4/5 | 80.0% | $0.0018 | $5.34 |
| cheap/csv_to_markdown | 3/5 | 60.0% | $0.0024 | $12.45 |
| cheap/dedupe_emails | 5/5 | 100.0% | $0.0010 | $0.0010 |
| cheap/extract_order_ids | 1/5 | 20.0% | $0.0072 | $82.67 |
| cheap/fizzbuzz_range | 3/5 | 60.0% | $0.0024 | $15.56 |
| cheap/iso_date | 3/5 | 60.0% | $0.0024 | $12.00 |
| cheap/json_address | 3/5 | 60.0% | $0.0022 | $12.89 |
| cheap/normalize_phone | 4/5 | 80.0% | $0.0012 | $4.67 |
| cheap/parse_invoice_total | 2/5 | 40.0% | $0.0041 | $31.34 |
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
