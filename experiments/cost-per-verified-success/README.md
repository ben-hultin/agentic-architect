# Cost per verified success, including human time

People publish token prices and demo win-rates. They almost never publish **cost per verified success** after failed runs and the minutes spent fixing them. Pricing arguments (usage vs flat vs per-seat vs outcome) then happen without a denominator.

This harness measures that denominator on a small, boring, automatically checkable task set.

## Hypothesis

After counting failures and human fix time, a cheaper model can have a **higher fully-loaded cost per verified success** than a frontier model — even when its list price per token is much lower — whenever it fails often enough that a person has to finish the job.

The reverse is also possible. The experiment exists to produce the number, not to assume the sign.

## Method

1. Default battery: ten tasks in `tasks/task_set_hard_2.yaml` (stacked invoice math, ordered incident policy, SLA due date with holidays, open-order log extraction, Gmail dot dedupe, comma-in-name address JSON, business-day counting code, Hamilton allocation, summer Eastern DST timestamp, half-open interval merge). Each has a deterministic verifier. Target per-model success around **40–85%** on live runs. Easier batteries: `tasks/task_set.yaml` (invoice total, phone/E.164, etc.) and `tasks/task_set_hard.yaml` (credits, DST, hidden Python cases) via `--tasks`.
2. Three models from `config.yaml` (default: `budget` = gemini-3.1-flash-lite, `cheap` = gemini-3.6-flash, `frontier` = gemini-4-hydrogen).
3. Each model runs each task **5** times (`runs_per_task`). Temperature is 0.3 so trials can still vary.
4. A run may retry up to `max_retries` extra completions if verification fails. Tokens from every attempt are billed to that run. `retries` is the extra attempt count. Observed success rate is therefore higher than the per-attempt `mock_success_rate` used in dry-run.
5. A run is a **verified success** only if the final output passes the task verifier. There is no partial credit.
6. Human fix minutes start at `0`. After a real run, record the minutes a person actually spent making a failed output usable (see below). Dry-run can fill fake minutes with `--simulate-human-time` so the summary pipeline is testable; do not publish those as real labor.

Default matrix: `10 tasks × 3 models × 5 trials = 150` logged runs.

## Metrics

Let `c_i` be token cost of run `i`, `m_i` human fix minutes, `r` hourly rate, `v_i` 1 if verified else 0.

- Token cost: `c_i = (input_tokens_i / 1e6) * p_in + (output_tokens_i / 1e6) * p_out`
- Human cost: `h_i = (m_i / 60) * r`
- Success rate: `sum(v_i) / n`
- **Token CPVS:** `sum(c_i) / sum(v_i)`
- **Fully-loaded CPVS:** `sum(c_i + h_i) / sum(v_i)`

Failed runs stay in the numerator. If there are zero verified successes, CPVS is `n/a`.

Also reported: mean/sample stdev of per-run token cost, mean retries, mean fix minutes on failures, Wilson 95% CI on success rate, and fully-loaded CPVS at `$50 / $80 / $150` per hour (configurable).

## How to run

From this folder:

```bash
python3 -m pip install -r requirements.txt
python3 runner.py --dry-run --simulate-human-time --out-dir sample_results_hard_2
python3 -m pytest
```

`--dry-run` uses a deterministic mock. It does not call a network API and does not need keys.

Easy or intermediate task sets (explicit `--tasks`):

```bash
python3 runner.py --tasks tasks/task_set.yaml --dry-run --simulate-human-time --out-dir sample_results
python3 runner.py --tasks tasks/task_set_hard.yaml --dry-run --simulate-human-time --out-dir sample_results_hard
```

Live run (copy `.env.example` → `.env` and set `GEMINI_API_KEY`; defaults to hard_2 and `results_hard_2`):

```bash
cp .env.example .env   # edit GEMINI_API_KEY
python3 runner.py
```

**Pilot before a full run:** calibrate with one trial per cell, then inspect failures before spending on 150 runs:

```bash
python3 runner.py --config config_pilot.yaml
```

Target per-model success around **40–85%** on the pilot. If every model is near 100%, sharpen distractors in `tasks/task_set_hard_2.yaml` and re-pilot.

Re-analyze an existing log at a different labor rate:

```bash
python3 analyze.py --log results_hard_2/runs.jsonl --hourly-rate 150 --out-dir results_hard_2
```

Outputs in the out dir:

- `runs.jsonl` — one record per run, flushed after each trial so a crash still leaves paid completions
- `summary.md` — tables meant to paste into a post (includes mean fix minutes on failures)
- `summary.csv` — the same numbers, including model × task rows
- `cpvs.svg` — bar chart of fully-loaded CPVS by model

Update `config.yaml` before a live run: model ids, **current** vendor prices, run count, hourly rate. Cite the price-list date when you publish.

## How to log human fix time

After a real failure, write down how long it took to make the output usable (edit, rerun, test, merge). Then:

```bash
python3 record_fix_time.py --log results_hard_2/runs.jsonl --run-id <id> --minutes 12
```

Or, if you know the coordinates:

```bash
python3 record_fix_time.py --log results_hard_2/runs.jsonl --task invoice_due_after_stacked_adjustments --model cheap --trial 0 --minutes 12
```

Then rerun `analyze.py`. Successful runs can stay at 0 minutes unless you still had to touch them.

## How to publish

1. Run live, not dry-run. Dry-run mock success rates are **scripted** (`mock_success_rate` in config) so the pipeline can be tested; they are not measurements.
2. Record real fix minutes. State the hourly rate(s) you used.
3. Post `summary.md` plus `cpvs.svg`. Include n, success-rate CI, both CPVS columns, and the price-list date.
4. Do not commit API keys. `.env` is gitignored; only `.env.example` is in the repo.

## Layout

- `config.yaml` — models, prices, run count, labor rate; `output_dir` defaults to `results_hard_2`
- `tasks/task_set_hard_2.yaml` — default ten tasks (live battery)
- `tasks/task_set.yaml` — easy ten tasks (`--tasks`)
- `tasks/task_set_hard.yaml` — intermediate hard ten tasks (`--tasks`)
- `config_pilot.yaml` — one trial per task/model for live calibration (`results_hard_4_pilot`)
- `runner.py` / `analyze.py` / `record_fix_time.py` — CLIs
- `dao/llm/` — completion API hook
- `services/` — Gemini (`google-genai`) + mock
- `*_test.py` — tests next to the code they cover
- `results/` — prior easy-set live snapshot (not overwritten by default runs)
- `sample_results/` — checked-in dry-run snapshot for the easy set (not live data)
- `sample_results_hard/` — checked-in dry-run snapshot for the hard set (not live data)
