# Cost per verified success

- Mode: **dry-run / mock (not live API data)**
- Runs: **150** (112 verified)
- Human hourly rate: **$80**
- Models: budget (gemini-3.1-flash-lite), cheap (gemini-3.6-flash), frontier (gemini-4-hydrogen)

## Headline

| Model | N | Verified | Success rate | 95% CI | Token CPVS | Fully-loaded CPVS | Mean token $ | Stdev token $ | Mean retries | Mean fix min (failures) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | 50 | 24 | 48.0% | 34.8%–61.5% | $0.0013 | $25.72 | $0.0006 | $0.0002 | 0.68 | 17.8 |
| cheap | 50 | 39 | 78.0% | 64.8%–87.2% | $0.0016 | $5.30 | $0.0013 | $0.0004 | 0.52 | 14.1 |
| frontier | 50 | 49 | 98.0% | 89.5%–99.6% | $0.0028 | $0.2204 | $0.0027 | $0.0008 | 0.12 | 8.0 |

## Sensitivity to human hourly rate

Fully-loaded cost per verified success at different values of knowledge-worker time.

| Model | $50/hr | $80/hr | $150/hr |
| --- | --- | --- | --- |
| budget | $16.08 | $25.72 | $48.23 |
| cheap | $3.31 | $5.30 | $9.94 |
| frontier | $0.1388 | $0.2204 | $0.4109 |

## Per-task

| Task | N | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- | --- |
| business_days_between | 15 | 10 | 66.7% | $0.0027 | $11.60 |
| classify_ticket_p1_degraded | 15 | 10 | 66.7% | $0.0024 | $9.60 |
| csv_markdown_ragged_row | 15 | 11 | 73.3% | $0.0021 | $8.49 |
| dedupe_emails_strip_plus_tags | 15 | 9 | 60.0% | $0.0024 | $14.37 |
| extract_ord_four_digits_only | 15 | 10 | 66.7% | $0.0021 | $11.34 |
| invoice_amount_due_after_credit | 15 | 12 | 80.0% | $0.0016 | $5.56 |
| invoice_which_total_usd | 15 | 15 | 100.0% | $0.0014 | $0.0014 |
| iso_date_edt_summer | 15 | 9 | 60.0% | $0.0024 | $13.93 |
| json_address_comma_in_name | 15 | 14 | 93.3% | $0.0018 | $1.81 |
| merge_touching_intervals | 15 | 12 | 80.0% | $0.0022 | $5.78 |

## Per model × task

| Model/task | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- |
| budget/business_days_between | 2/5 | 40.0% | $0.0019 | $38.00 |
| budget/classify_ticket_p1_degraded | 2/5 | 40.0% | $0.0014 | $34.00 |
| budget/csv_markdown_ragged_row | 2/5 | 40.0% | $0.0014 | $38.67 |
| budget/dedupe_emails_strip_plus_tags | 1/5 | 20.0% | $0.0032 | $89.34 |
| budget/extract_ord_four_digits_only | 1/5 | 20.0% | $0.0032 | $93.34 |
| budget/invoice_amount_due_after_credit | 3/5 | 60.0% | $0.0010 | $16.89 |
| budget/invoice_which_total_usd | 5/5 | 100.0% | $0.0006 | $0.0006 |
| budget/iso_date_edt_summer | 1/5 | 20.0% | $0.0032 | $90.67 |
| budget/json_address_comma_in_name | 4/5 | 80.0% | $0.0007 | $6.33 |
| budget/merge_touching_intervals | 3/5 | 60.0% | $0.0011 | $15.56 |
| cheap/business_days_between | 3/5 | 60.0% | $0.0026 | $13.34 |
| cheap/classify_ticket_p1_degraded | 4/5 | 80.0% | $0.0014 | $4.33 |
| cheap/csv_markdown_ragged_row | 4/5 | 80.0% | $0.0016 | $4.00 |
| cheap/dedupe_emails_strip_plus_tags | 3/5 | 60.0% | $0.0022 | $13.34 |
| cheap/extract_ord_four_digits_only | 4/5 | 80.0% | $0.0016 | $5.00 |
| cheap/invoice_amount_due_after_credit | 4/5 | 80.0% | $0.0012 | $4.00 |
| cheap/invoice_which_total_usd | 5/5 | 100.0% | $0.0014 | $0.0014 |
| cheap/iso_date_edt_summer | 3/5 | 60.0% | $0.0024 | $11.56 |
| cheap/json_address_comma_in_name | 5/5 | 100.0% | $0.0012 | $0.0012 |
| cheap/merge_touching_intervals | 4/5 | 80.0% | $0.0015 | $5.67 |
| frontier/business_days_between | 5/5 | 100.0% | $0.0031 | $0.0031 |
| frontier/classify_ticket_p1_degraded | 4/5 | 80.0% | $0.0039 | $2.67 |
| frontier/csv_markdown_ragged_row | 5/5 | 100.0% | $0.0028 | $0.0028 |
| frontier/dedupe_emails_strip_plus_tags | 5/5 | 100.0% | $0.0023 | $0.0023 |
| frontier/extract_ord_four_digits_only | 5/5 | 100.0% | $0.0022 | $0.0022 |
| frontier/invoice_amount_due_after_credit | 5/5 | 100.0% | $0.0023 | $0.0023 |
| frontier/invoice_which_total_usd | 5/5 | 100.0% | $0.0022 | $0.0022 |
| frontier/iso_date_edt_summer | 5/5 | 100.0% | $0.0022 | $0.0022 |
| frontier/json_address_comma_in_name | 5/5 | 100.0% | $0.0033 | $0.0033 |
| frontier/merge_touching_intervals | 5/5 | 100.0% | $0.0034 | $0.0034 |

## Formulas

- Token cost of a run: `c_i = (input_tokens_i / 1e6) * p_in + (output_tokens_i / 1e6) * p_out`
- Human cost of a run: `h_i = (fix_minutes_i / 60) * hourly_rate`
- Cost per verified success (tokens only): `sum(c_i) / sum(v_i)`
- Fully-loaded CPVS: `sum(c_i + h_i) / sum(v_i)`
- Failed runs stay in the numerator. If `sum(v_i) = 0`, CPVS is `n/a`.
- Success-rate confidence intervals use the Wilson score interval at 95%.
