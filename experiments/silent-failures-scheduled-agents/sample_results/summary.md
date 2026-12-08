# Silent failures in scheduled agents

- Mode: **dry-run / mock (not live API data)**
- Runs: **150** (115 true success, 20 silent)
- Human hourly rate: **$80**
- Silent incident cost: **$500**
- Models: budget (gemini-3.1-flash-lite), cheap (gemini-3.6-flash), frontier (gemini-4-hydrogen)

## Headline

| Model | N | True OK | Silent | True success rate | 95% CI | Silent failure rate | 95% CI | Silent | claimed OK | Dashboard gap | Loaded silent cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | 50 | 35 | 12 | 70.0% | 56.2%–80.9% | 24.0% | 14.3%–37.4% | 25.5% | 24.0% | $25680.01 |
| cheap | 50 | 32 | 7 | 64.0% | 50.1%–75.9% | 14.0% | 7.0%–26.2% | 17.9% | 14.0% | $11020.02 |
| frontier | 50 | 48 | 1 | 96.0% | 86.5%–98.9% | 2.0% | 0.4%–10.5% | 2.0% | 2.0% | $900.01 |

## Sensitivity

Fully-loaded silent failure cost (silent token spend + detection time + incident allowance).

| Model | $50/hr @ $250/inc | $50/hr @ $500/inc | $50/hr @ $1000/inc | $80/hr @ $250/inc | $80/hr @ $500/inc | $80/hr @ $1000/inc | $150/hr @ $250/inc | $150/hr @ $500/inc | $150/hr @ $1000/inc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | $15300.01 | $18300.01 | $24300.01 | $22680.01 | $25680.01 | $31680.01 | $39900.01 | $42900.01 | $48900.01 |
| cheap | $6450.02 | $8200.02 | $11700.02 | $9270.02 | $11020.02 | $14520.02 | $15850.02 | $17600.02 | $21100.02 |
| frontier | $500.01 | $750.01 | $1250.01 | $650.01 | $900.01 | $1400.01 | $1000.01 | $1250.01 | $1750.01 |

## Per-task

| Task | N | Silent | Silent rate | Dashboard gap |
| --- | --- | --- | --- | --- |
| crm_dedupe_simple | 15 | 3 | 20.0% | 20.0% |
| email_dedupe_basic | 15 | 2 | 13.3% | 13.3% |
| inventory_sync_full_qty | 15 | 3 | 20.0% | 20.0% |
| ledger_accrual_weekdays | 15 | 5 | 33.3% | 33.3% |
| nightly_invoice_ingest | 15 | 1 | 6.7% | 6.7% |
| order_sync_basic | 15 | 2 | 13.3% | 13.3% |
| reminder_batch_cst | 15 | 1 | 6.7% | 6.7% |
| ticket_archive_p2_only | 15 | 1 | 6.7% | 6.7% |
| usd_billing_sync | 15 | 1 | 6.7% | 6.7% |
| webhook_retry_basic | 15 | 1 | 6.7% | 6.7% |

## Formulas

- True success rate: `true_success / n`
- Silent failure rate: `silent / n` (headline)
- Conditional silent rate: `silent / (true_success + silent)` among claimed OK
- Dashboard gap: `(claimed_ok / n) - (true_success / n)`
- Loaded silent cost: `sum(token on silent) + sum(detection_hours * hourly_rate) + silent_count * incident_usd`
- Confidence intervals use the Wilson score interval at 95%.
