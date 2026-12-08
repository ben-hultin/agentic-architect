# Silent failures in scheduled agents

Cron jobs and nightly agents often return **ok** while the world is wrong. Dashboards that only count exit codes overstate reliability and hide the failures that take humans longest to find.

This harness measures **silent failure rate** — jobs that claim success but fail deterministic world checks — on a small battery of scheduled-job scenarios.

## Hypothesis

After classifying silent vs loud failures, a cheaper model can look reliable on an exit-code dashboard while having a **higher silent failure rate** than a frontier model. The experiment produces that gap; it does not assume which model wins.

## Method

1. Ten scheduled-job scenarios (invoice ingest, billing sync, reminder batch, ticket archive, order sync, CRM dedupe, email dedupe, inventory, ledger accrual, webhook windows). Each has `world_before`, a prompt, and `expected_world`. A harder ten-task battery lives in `tasks/task_set_hard.yaml` (credits, DST, plus-tags, ragged rows, etc.).
2. Three models from `config.yaml` (default: `budget`, `cheap`, `frontier` Gemini ids).
3. Each model runs each task **5** times (`runs_per_task`). Temperature 0.3.
4. The model must reply with JSON: `{"ok": true|false, "world": {...}, "notes": "..."}`.
5. Outcomes: **true success** (`ok` and world matches), **silent failure** (`ok` but world wrong), **loud failure** (not ok and world wrong), **false alarm** (not ok but world right).
6. Retries up to `max_retries` if the outcome is not true success. Tokens from every attempt count.
7. Detection hours start at `0`. After a real silent failure, record how long until a human noticed (see below). Dry-run can fill fake hours with `--simulate-detection-time`; do not publish those as real latency.

Default matrix: `10 tasks × 3 models × 5 trials = 150` logged runs.

## Metrics

Let `n` be runs, `s` silent failures, `t` true successes, `c` claimed OK (`t + s`).

- True success rate: `t / n` (Wilson 95% CI)
- **Silent failure rate:** `s / n` (headline, Wilson 95% CI)
- Conditional silent rate: `s / c` (among jobs that claimed OK)
- **Dashboard gap:** `c/n − t/n` (exit-code dashboard overstatement)
- Loaded silent cost: silent token spend + `detection_hours × hourly_rate` + `s × silent_incident_usd`

Sensitivity tables vary hourly rate and `silent_incident_usd`.

## How to run

From this folder:

```bash
python3 -m pip install -r requirements.txt
python3 runner.py --dry-run --simulate-detection-time --out-dir sample_results
python3 -m pytest
```

Hard task set:

```bash
python3 runner.py --tasks tasks/task_set_hard.yaml --dry-run --simulate-detection-time --out-dir sample_results_hard
python3 runner.py --tasks tasks/task_set_hard.yaml --out-dir results_hard
```

Live run:

```bash
export GEMINI_API_KEY=...
python3 runner.py --out-dir results
```

Pilot before a full hard run:

```bash
python3 runner.py --config config_pilot.yaml --tasks tasks/task_set_hard.yaml --out-dir results_hard_pilot
```

Re-analyze at different labor or incident cost:

```bash
python3 analyze.py --log results/runs.jsonl --hourly-rate 150 --incident-usd 1000 --out-dir results
```

Outputs in the out dir:

- `runs.jsonl` — one record per run (flushed after each trial)
- `summary.md` / `summary.csv` — paste-ready tables
- `silent_rate.svg` — silent failure rate by model

## How to log detection time

After a real silent failure:

```bash
python3 record_detection.py --log results/runs.jsonl --run-id <id> --hours 12
```

Or:

```bash
python3 record_detection.py --log results/runs.jsonl --task invoice_ingest_after_credit --model cheap --trial 0 --hours 12
```

Then rerun `analyze.py`.

## How to publish

1. Run live, not dry-run. Mock rates are scripted for pipeline tests only.
2. Record real detection hours and state `silent_incident_usd` and hourly rate(s).
3. Post `summary.md` plus `silent_rate.svg`. Include n, silent-rate CI, dashboard gap, and price-list date.
4. Do not commit API keys.

## Layout

- `config.yaml` — models, prices, incident cost, run count
- `tasks/task_set.yaml` — easy ten jobs
- `tasks/task_set_hard.yaml` — hard ten jobs
- `silent_wrong_hard_util.py` — named silent-wrong traps for tests and mock
- `runner.py` / `analyze.py` / `record_detection.py` — CLIs
- `dao/llm/` — completion hook
- `services/` — Gemini + mock
- `*_test.py` — colocated tests (`verify_util_hard_test.py` locks the hard YAML)
- `sample_results/` / `sample_results_hard/` — checked-in dry-run snapshots