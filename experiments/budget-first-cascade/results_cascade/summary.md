# Budget-first cascade

- Mode: **live API**
- Trials: **30** (29 verified)
- Models: budget (gemini-3.1-flash-lite), cheap (gemini-3.6-flash), frontier (gemini-4-hydrogen)

## One-slide brief

**Budget-first model cascade (verified hard tasks, live API)**

| | Cascade | Budget only | Frontier only |
| --- | --- | --- | --- |
| Verified success | **96.7%** (29/30) | 66.7% | 86.7% |
| Total token spend | **$0.020** | $0.010 | $0.036 |
| Cost per verified success | $0.0007 | $0.0005 | $0.0014 |

**Mechanism:** Solve on flash-lite → verifier → on failure, summarize on budget → escalate to flash → then hydrogen (no same-tier retries).

**Takeaway:** ~**2×** budget-only cost for **+30 pts** success vs budget-only; **~45%** cheaper than always-frontier with **+10 pts** success. Two-thirds of wins never leave budget; **8** wrong budget/cheap answers recovered by escalation; **1** residual miss (`json_address_comma_in_name`).

## Narrative

We ran a tiered cascade on the same hard verifier suite as the cost experiment: start on the cheapest model, reject failures with the task verifier, optionally summarize the failed attempt on budget, then step up to mid-tier and frontier models without retrying the same model twice. Across 30 live trials, **29 verified** (96.7%). Spend stayed in the **~2¢** band for the full batch—about half what frontier-only would have cost—while beating frontier-only on accuracy.

Most tasks are “easy” for the stack: classification, SLA dates, order extraction, and timezone formatting passed every time on budget alone. Escalation showed up where we expected friction—stacked invoice math (always cheap), Gmail dedupe and small Python tasks (mix of budget and cheap), and structural parsing or codegen (comma-in-name JSON and interval merge, sometimes through frontier). The summarize step is doing real work: eight times a lower tier was silently wrong and a higher tier fixed it after the failure was distilled.

The open hole is narrow but instructive. One trial exhausted all three tiers on address JSON because every model “normalized” `Doe, Jane` to `Jane Doe`. That task also drove most frontier calls and dollars. For production, the cascade looks like a sensible default—cheap by default, pay for depth only when the verifier says no—with task-specific tuning or prompts still worth it on brittle parsing specs.

## Headline

| Trials | Verified | Success rate | 95% CI | Input tokens | Output tokens | Total token $ | Token CPVS | Mean retries | Passing mix | Residual silent | Caught silent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 29 | 96.7% | 83.3%–99.4% | 13184 | 6342 | $0.0197 | $0.0007 | 0.50 | budget 19, cheap 7, frontier 3, none 1 | 1 | 8 |

## Per task

| Task | N | Verified | Success rate | Input tokens | Output tokens | Total $ | Mean retries | Passing mix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| invoice_due_after_stacked_adjustments | 3 | 3 | 100.0% | 2194 | 459 | $0.0015 | 1.00 | budget 0, cheap 3, frontier 0, none 0 |
| classify_ticket_ordered_policy | 3 | 3 | 100.0% | 711 | 6 | $0.0002 | 0.00 | budget 3, cheap 0, frontier 0, none 0 |
| sla_due_date_after_close | 3 | 3 | 100.0% | 291 | 30 | $0.0001 | 0.00 | budget 3, cheap 0, frontier 0, none 0 |
| extract_latest_open_orders | 3 | 3 | 100.0% | 840 | 62 | $0.0003 | 0.00 | budget 3, cheap 0, frontier 0, none 0 |
| dedupe_emails_gmail_dots | 3 | 3 | 100.0% | 1150 | 280 | $0.0008 | 0.33 | budget 2, cheap 1, frontier 0, none 0 |
| json_address_comma_in_name | 3 | 2 | 66.7% | 2928 | 1218 | $0.0059 | 2.00 | budget 0, cheap 0, frontier 2, none 1 |
| business_days_between | 3 | 3 | 100.0% | 977 | 1240 | $0.0027 | 0.33 | budget 2, cheap 1, frontier 0, none 0 |
| largest_remainder_allocate | 3 | 3 | 100.0% | 1488 | 1328 | $0.0027 | 0.33 | budget 2, cheap 1, frontier 0, none 0 |
| iso_date_edt_summer | 3 | 3 | 100.0% | 177 | 75 | $0.0001 | 0.00 | budget 3, cheap 0, frontier 0, none 0 |
| merge_half_open_intervals | 3 | 3 | 100.0% | 2428 | 1644 | $0.0055 | 1.00 | budget 1, cheap 1, frontier 1, none 0 |

## Per run

| Run | Task | Trial | Input tokens | Output tokens | Cost | Success | Passing model | Retries | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1ff7413a8d0f | invoice_due_after_stacked_adjustments | 0 | 805 | 227 | $0.0006 | yes | cheap | 1 | true_success |
| 078241b45a92 | invoice_due_after_stacked_adjustments | 1 | 692 | 114 | $0.0004 | yes | cheap | 1 | true_success |
| af392c1439b1 | invoice_due_after_stacked_adjustments | 2 | 697 | 118 | $0.0004 | yes | cheap | 1 | true_success |
| bbf284d81cfc | classify_ticket_ordered_policy | 0 | 237 | 2 | $0.0001 | yes | budget | 0 | true_success |
| b20614654ca5 | classify_ticket_ordered_policy | 1 | 237 | 2 | $0.0001 | yes | budget | 0 | true_success |
| 3b7e7899a089 | classify_ticket_ordered_policy | 2 | 237 | 2 | $0.0001 | yes | budget | 0 | true_success |
| b90ce7cdbc75 | sla_due_date_after_close | 0 | 97 | 10 | $0.000034 | yes | budget | 0 | true_success |
| 98f618edf452 | sla_due_date_after_close | 1 | 97 | 10 | $0.000034 | yes | budget | 0 | true_success |
| 5dfe3bf62190 | sla_due_date_after_close | 2 | 97 | 10 | $0.000034 | yes | budget | 0 | true_success |
| 51b69e7e3aac | extract_latest_open_orders | 0 | 280 | 23 | $0.0001 | yes | budget | 0 | true_success |
| b80501eaf7db | extract_latest_open_orders | 1 | 280 | 16 | $0.0001 | yes | budget | 0 | true_success |
| f7bdaa224531 | extract_latest_open_orders | 2 | 280 | 23 | $0.0001 | yes | budget | 0 | true_success |
| 0c3de1545af3 | dedupe_emails_gmail_dots | 0 | 804 | 204 | $0.0006 | yes | cheap | 1 | true_success |
| 1262c02a1b6a | dedupe_emails_gmail_dots | 1 | 173 | 38 | $0.0001 | yes | budget | 0 | true_success |
| 893c29c7c266 | dedupe_emails_gmail_dots | 2 | 173 | 38 | $0.0001 | yes | budget | 0 | true_success |
| 24821da01b9f | json_address_comma_in_name | 0 | 985 | 415 | $0.0020 | yes | frontier | 2 | true_success |
| c42f1fafa464 | json_address_comma_in_name | 1 | 1001 | 429 | $0.0021 | yes | frontier | 2 | true_success |
| 48407f6ec648 | json_address_comma_in_name | 2 | 942 | 374 | $0.0018 | no | none | 2 | silent_failure |
| 1ff49ab75d3c | business_days_between | 0 | 96 | 229 | $0.0004 | yes | budget | 0 | true_success |
| e63122f5ca75 | business_days_between | 1 | 96 | 229 | $0.0004 | yes | budget | 0 | true_success |
| dc8ad3ba2724 | business_days_between | 2 | 785 | 782 | $0.0020 | yes | cheap | 1 | true_success |
| 42e277f3f4f5 | largest_remainder_allocate | 0 | 177 | 336 | $0.0005 | yes | budget | 0 | true_success |
| 7d41c168e35f | largest_remainder_allocate | 1 | 177 | 280 | $0.0005 | yes | budget | 0 | true_success |
| 7d77d16e5454 | largest_remainder_allocate | 2 | 1134 | 712 | $0.0017 | yes | cheap | 1 | true_success |
| 33de9323cb5e | iso_date_edt_summer | 0 | 59 | 25 | $0.000049 | yes | budget | 0 | true_success |
| 75f17bde3dc9 | iso_date_edt_summer | 1 | 59 | 25 | $0.000049 | yes | budget | 0 | true_success |
| 0eac448ff82e | iso_date_edt_summer | 2 | 59 | 25 | $0.000049 | yes | budget | 0 | true_success |
| 2a0a23b800ec | merge_half_open_intervals | 0 | 1510 | 880 | $0.0038 | yes | frontier | 2 | true_success |
| b3625c86feb6 | merge_half_open_intervals | 1 | 114 | 223 | $0.0004 | yes | budget | 0 | true_success |
| 65d21a1787a0 | merge_half_open_intervals | 2 | 804 | 541 | $0.0013 | yes | cheap | 1 | true_success |

## Comparison

| Strategy | N | Success rate | Input tokens | Output tokens | Total token $ | Token CPVS |
| --- | --- | --- | --- | --- | --- | --- |
| cascade | 30 | 96.7% | 13184 | 6342 | $0.0197 | $0.0007 |
| budget only (independent) | 30 | 66.7% | 7721 | 5882 | $0.0104 | $0.0005 |
| cheap only (independent) | 30 | 80.0% | 5840 | 4079 | $0.0152 | $0.0006 |
| frontier only (independent) | 30 | 86.7% | 6714 | 3421 | $0.0357 | $0.0014 |

Experiment 1's frontier cost includes up to two same-model retries; this cascade never retries a tier.

## Formulas

- Token cost of a call: `(input_tokens / 1e6) * that model's input price + (output_tokens / 1e6) * output price`
- Trial cost: sum of solve and summary calls, each priced on the tier that made the call
- Success rate: `verified / n`
- Token CPVS: `total token $ / verified` (`n/a` when verified is 0)
- Retries: escalations before stop (0 budget, 1 cheap, 2 frontier)
- Residual silent: final outcome is still a verifier rejection
- Caught silent: an earlier tier was silently wrong and a later tier passed
