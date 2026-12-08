# Cost per verified success

- Mode: **live API**
- Runs: **90** (70 verified)
- Human hourly rate: **$80**
- Models: budget (gemini-3.1-flash-lite), cheap (gemini-3.6-flash), frontier (gemini-4-hydrogen)

## Headline

| Model | N | Verified | Success rate | 95% CI | Token CPVS | Fully-loaded CPVS | Total token $ | Total human $ | Total cost $ | Mean token $ | Stdev token $ | Mean retries | Mean fix min (failures) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | 30 | 20 | 66.7% | 48.8%–80.8% | $0.0005 | $0.0005 | $0.0104 | $0.0000 | $0.0104 | $0.0003 | $0.0004 | 0.83 | 0.0 |
| cheap | 30 | 24 | 80.0% | 62.7%–90.5% | $0.0006 | $0.0006 | $0.0152 | $0.0000 | $0.0152 | $0.0005 | $0.0006 | 0.57 | 0.0 |
| frontier | 30 | 26 | 86.7% | 70.3%–94.7% | $0.0014 | $0.0014 | $0.0357 | $0.0000 | $0.0357 | $0.0012 | $0.0014 | 0.33 | 0.0 |

## Sensitivity to human hourly rate

Fully-loaded cost per verified success at different values of knowledge-worker time.

| Model | $50/hr | $80/hr | $150/hr |
| --- | --- | --- | --- |
| budget | $0.0005 | $0.0005 | $0.0005 |
| cheap | $0.0006 | $0.0006 | $0.0006 |
| frontier | $0.0014 | $0.0014 | $0.0014 |

## Per-task

| Task | N | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- | --- |
| business_days_between | 9 | 3 | 33.3% | $0.0078 | $0.0078 |
| classify_ticket_ordered_policy | 9 | 9 | 100.0% | $0.0002 | $0.0002 |
| dedupe_emails_gmail_dots | 9 | 8 | 88.9% | $0.0004 | $0.0004 |
| extract_latest_open_orders | 9 | 9 | 100.0% | $0.0003 | $0.0003 |
| invoice_due_after_stacked_adjustments | 9 | 6 | 66.7% | $0.0003 | $0.0003 |
| iso_date_edt_summer | 9 | 9 | 100.0% | $0.0002 | $0.0002 |
| json_address_comma_in_name | 9 | 3 | 33.3% | $0.0017 | $0.0017 |
| largest_remainder_allocate | 9 | 7 | 77.8% | $0.0017 | $0.0017 |
| merge_half_open_intervals | 9 | 8 | 88.9% | $0.0010 | $0.0010 |
| sla_due_date_after_close | 9 | 8 | 88.9% | $0.0003 | $0.0003 |

## Per model × task

| Model/task | Verified | Success rate | Token CPVS | Fully-loaded CPVS |
| --- | --- | --- | --- | --- |
| budget/business_days_between | 3/3 | 100.0% | $0.0005 | $0.0005 |
| budget/classify_ticket_ordered_policy | 3/3 | 100.0% | $0.0001 | $0.0001 |
| budget/dedupe_emails_gmail_dots | 2/3 | 66.7% | $0.0004 | $0.0004 |
| budget/extract_latest_open_orders | 3/3 | 100.0% | $0.0001 | $0.0001 |
| budget/invoice_due_after_stacked_adjustments | 0/3 | 0.0% | n/a | n/a |
| budget/iso_date_edt_summer | 3/3 | 100.0% | $0.000049 | $0.000049 |
| budget/json_address_comma_in_name | 0/3 | 0.0% | n/a | n/a |
| budget/largest_remainder_allocate | 1/3 | 33.3% | $0.0035 | $0.0035 |
| budget/merge_half_open_intervals | 2/3 | 66.7% | $0.0012 | $0.0012 |
| budget/sla_due_date_after_close | 3/3 | 100.0% | $0.000034 | $0.000034 |
| cheap/business_days_between | 0/3 | 0.0% | n/a | n/a |
| cheap/classify_ticket_ordered_policy | 3/3 | 100.0% | $0.0001 | $0.0001 |
| cheap/dedupe_emails_gmail_dots | 3/3 | 100.0% | $0.0002 | $0.0002 |
| cheap/extract_latest_open_orders | 3/3 | 100.0% | $0.0002 | $0.0002 |
| cheap/invoice_due_after_stacked_adjustments | 3/3 | 100.0% | $0.0001 | $0.0001 |
| cheap/iso_date_edt_summer | 3/3 | 100.0% | $0.0001 | $0.0001 |
| cheap/json_address_comma_in_name | 0/3 | 0.0% | n/a | n/a |
| cheap/largest_remainder_allocate | 3/3 | 100.0% | $0.0006 | $0.0006 |
| cheap/merge_half_open_intervals | 3/3 | 100.0% | $0.0006 | $0.0006 |
| cheap/sla_due_date_after_close | 3/3 | 100.0% | $0.0002 | $0.0002 |
| frontier/business_days_between | 0/3 | 0.0% | n/a | n/a |
| frontier/classify_ticket_ordered_policy | 3/3 | 100.0% | $0.0004 | $0.0004 |
| frontier/dedupe_emails_gmail_dots | 3/3 | 100.0% | $0.0006 | $0.0006 |
| frontier/extract_latest_open_orders | 3/3 | 100.0% | $0.0006 | $0.0006 |
| frontier/invoice_due_after_stacked_adjustments | 3/3 | 100.0% | $0.0003 | $0.0003 |
| frontier/iso_date_edt_summer | 3/3 | 100.0% | $0.0003 | $0.0003 |
| frontier/json_address_comma_in_name | 3/3 | 100.0% | $0.0006 | $0.0006 |
| frontier/largest_remainder_allocate | 3/3 | 100.0% | $0.0022 | $0.0022 |
| frontier/merge_half_open_intervals | 3/3 | 100.0% | $0.0012 | $0.0012 |
| frontier/sla_due_date_after_close | 2/3 | 66.7% | $0.0008 | $0.0008 |

## Formulas

- Token cost of a run: `c_i = (input_tokens_i / 1e6) * p_in + (output_tokens_i / 1e6) * p_out`
- Human cost of a run: `h_i = (fix_minutes_i / 60) * hourly_rate`
- Total token spend (per model): `sum(c_i)` over all runs
- Total human spend (per model): `sum(h_i)` at the headline hourly rate
- Total cost (per model): `sum(c_i + h_i)`
- Cost per verified success (tokens only): `sum(c_i) / sum(v_i)`
- Fully-loaded CPVS: `sum(c_i + h_i) / sum(v_i)`
- Failed runs stay in the numerator. If `sum(v_i) = 0`, CPVS is `n/a`.
- Success-rate confidence intervals use the Wilson score interval at 95%.
