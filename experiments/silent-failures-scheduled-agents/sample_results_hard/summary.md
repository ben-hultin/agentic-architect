# Silent failures in scheduled agents

- Mode: **dry-run / mock (not live API data)**
- Runs: **150** (110 true success, 21 silent)
- Human hourly rate: **$80**
- Silent incident cost: **$500**
- Models: budget (gemini-3.1-flash-lite), cheap (gemini-3.6-flash), frontier (gemini-4-hydrogen)

## Headline

| Model | N | True OK | Silent | True success rate | 95% CI | Silent failure rate | 95% CI | Silent | claimed OK | Dashboard gap | Loaded silent cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | 50 | 31 | 11 | 62.0% | 48.2%–74.1% | 22.0% | 12.8%–35.2% | 26.2% | 22.0% | $22860.01 |
| cheap | 50 | 32 | 9 | 64.0% | 50.1%–75.9% | 18.0% | 9.8%–30.8% | 22.0% | 18.0% | $14340.02 |
| frontier | 50 | 47 | 1 | 94.0% | 83.8%–97.9% | 2.0% | 0.4%–10.5% | 2.1% | 2.0% | $1060.01 |

## Sensitivity

Fully-loaded silent failure cost (silent token spend + detection time + incident allowance).

| Model | $50/hr @ $250/inc | $50/hr @ $500/inc | $50/hr @ $1000/inc | $80/hr @ $250/inc | $80/hr @ $500/inc | $80/hr @ $1000/inc | $150/hr @ $250/inc | $150/hr @ $500/inc | $150/hr @ $1000/inc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget | $13600.01 | $16350.01 | $21850.01 | $20110.01 | $22860.01 | $28360.01 | $35300.01 | $38050.01 | $43550.01 |
| cheap | $8400.02 | $10650.02 | $15150.02 | $12090.02 | $14340.02 | $18840.02 | $20700.02 | $22950.02 | $27450.02 |
| frontier | $600.01 | $850.01 | $1350.01 | $810.01 | $1060.01 | $1560.01 | $1300.01 | $1550.01 | $2050.01 |

## Per-task

| Task | N | Silent | Silent rate | Dashboard gap |
| --- | --- | --- | --- | --- |
| crm_name_comma_dedupe | 15 | 2 | 13.3% | 13.3% |
| dst_reminder_batch_edt | 15 | 2 | 13.3% | 13.3% |
| email_dedupe_plus_tags | 15 | 3 | 20.0% | 20.0% |
| inventory_ragged_rows | 15 | 2 | 13.3% | 13.3% |
| invoice_ingest_after_credit | 15 | 2 | 13.3% | 13.3% |
| ledger_business_days_accrual | 15 | 1 | 6.7% | 6.7% |
| order_id_exactly_four_digits | 15 | 2 | 13.3% | 13.3% |
| ticket_archive_degraded_not_p0 | 15 | 2 | 13.3% | 13.3% |
| usd_billing_ignore_eur | 15 | 3 | 20.0% | 20.0% |
| webhook_merge_touching_windows | 15 | 2 | 13.3% | 13.3% |

## Formulas

- True success rate: `true_success / n`
- Silent failure rate: `silent / n` (headline)
- Conditional silent rate: `silent / (true_success + silent)` among claimed OK
- Dashboard gap: `(claimed_ok / n) - (true_success / n)`
- Loaded silent cost: `sum(token on silent) + sum(detection_hours * hourly_rate) + silent_count * incident_usd`
- Confidence intervals use the Wilson score interval at 95%.
