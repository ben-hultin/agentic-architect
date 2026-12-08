# Budget-first cascade

Independent runs pay frontier prices on tasks a cheaper model already solves, and they retry the same model with the same prompt. This harness runs each task once up a ladder: budget, then cheap, then frontier. A failed attempt is checked before anything is trusted. The next tier gets a new session with the original task, a short step summary, and the error from the attempt that just failed.

## Hypothesis

Cascade success rate rises relative to budget-only and cheap-only, and token cost per verified success falls relative to frontier-only, because easy tasks never pay frontier prices and failures move up with a short brief instead of a full transcript.

The run reports the measured gap. It does not force the sign. Summary calls are billed, so a ladder that fails often can cost more than a cheap model that is simply retried.

## Method

1. Tasks come from `../cost-per-verified-success/tasks/task_set_hard_2.yaml` (ten deterministic checks: exact, JSON, set, Python). Prompts are unchanged.
2. Three models from `config.yaml`: `budget` (gemini-3.1-flash-lite), `cheap` (gemini-3.6-flash), `frontier` (gemini-4-hydrogen). Prices match the cost experiment.
3. Each task runs `runs_per_task` times (default 3). Temperature 0.3. One trial is one ladder, not three independent cells. Default matrix: `10 × 3 = 30` trials.
4. Every solve attempt is verified. **True success** stops the ladder. **Silent failure** is a checkable answer the verifier rejects. **Loud failure** is an API error, empty output, or unparseable JSON/Python. Both failures escalate.
5. On failure the same tier writes a step summary. That call is billed to the failing tier, then dropped. The next tier's prompt is built from scratch: original task, `Steps:`, and `Error:`. The error is the raw API or parse failure, or the check name plus what the model returned. It does not include the expected answer.
6. Frontier failure stops the ladder. There is no same-tier retry.

## Metrics

Per trial and per task: input tokens, output tokens, token USD, success, which tier passed, and retries (0, 1, or 2 escalations).

- Token cost of a call uses that call's model prices. Trial cost is the sum.
- Success rate: `verified / n`
- Token CPVS: `total token $ / verified`
- Residual silent rate: trials still silently wrong after frontier
- Caught silent: a tier was silently wrong and a later tier passed

The comparison table reads `results_cost/runs.jsonl` from the cost experiment for the same task ids. Experiment 1's frontier cost includes up to two same-model retries; this cascade never retries a tier. The silent-failure harness uses a different task battery, so its dollars are not subtracted here. What that harness does not do is hand the attempt error to a stronger model.

## How to run

From this folder:

```bash
python3 -m pip install -r requirements.txt
python3 runner.py --dry-run --out-dir sample_results
python3 -m pytest
```

`--dry-run` uses a deterministic mock. It does not call the network.

Live run (copy `.env.example` → `.env` and set `GEMINI_API_KEY`; `.env` is gitignored):

```bash
cp .env.example .env   # edit GEMINI_API_KEY
python3 runner.py
```

Pilot (one trial per task):

```bash
python3 runner.py --config config_pilot.yaml
```

Outputs in the out dir:

- `runs.jsonl` — one record per trial, including each solve and summary call
- `summary.md` — headline, per-task, per-run, and the comparison table
- `summary.csv` — the same per-task and per-run rows

If the cost-experiment log is missing, the summary still lists cascade metrics and says the baseline file was absent.

## Layout

- `config.yaml` — tier order, prices, run count, summary cap, paths
- `runner.py` — CLI. `run_experiment` is the single entry it calls
- `runner_util.py` — ladder, stop after frontier
- `handoff_util.py` — fresh prompt with `Steps:` and `Error:`
- `verify_util.py` / `classify_util.py` — verifier plus silent vs loud
- `dao/llm/` — completion hook
- `services/` — Gemini and mock
- `*_test.py` — tests next to the code they cover
