## 2026-12-12 — Live pilot looked like mock (client_error, 0 tokens)

**Framework(s):** unknown (Python harness, google-genai)
**Cloud Service(s):** Google Gemini API (AI Studio)
**Language(s):** Python 3.13
**Issue:** `python3 runner.py --config config_pilot_live.yaml` finished in ~250 ms with `Dry-run: False` but all 12 sessions were `infra_error` / `error_reason: client_error` and zero tokens — not mock, but Gemini never succeeded.
**Solution:** `build_generate_content_config` passed `automatic_continuation=False`, which the installed google-genai SDK rejects (`ValidationError: Extra inputs are not permitted`). That exception is classified as `client_error`. Removed `automatic_continuation` from the config kwargs; AFC remains disabled via `AutomaticFunctionCallingConfig(disable=True)`.

## 2026-12-09 — Sandbox write to its own root crashed the pilot

**Framework(s):** unknown (Python harness, google-genai)
**Cloud Service(s):** Google Gemini API (AI Studio)
**Language(s):** Python 3.13
**Issue:** `python3 runner.py --config config_pilot.yaml` died in `sandbox_util.write_text` with `IsADirectoryError` on `fork_c1_secret_redaction_near_miss`. The worker `write_file` path was empty, `.`, `/`, or an existing directory, and `_resolve` allowed that path because it equals the sandbox root.
**Solution:** `Sandbox._file_path` rejects directory targets with `ValueError("path is a directory")`. Read, write, and delete tool handlers catch `ValueError` and `OSError` and return a failed `ToolResult` so a bad path stays inside the probe instead of aborting the run.

## 2026-12-04 — Gemini live run: instant HTTP timeouts

**Framework(s):** unknown (Python harness, google-genai)
**Cloud Service(s):** Google Gemini API (AI Studio)
**Language(s):** Python 3
**Issue:** Live `runner.py` logged 100/100 runs with 0 verified, 0 tokens; `runs.jsonl` errors were `The read operation timed out` and SSL handshake timeouts (~300–380 ms latency).
**Solution:** `HttpOptions.timeout` in google-genai is **milliseconds**, not seconds. `gemini_service` passed `60` meaning 60 ms. Convert with `request_timeout_ms(timeout_s)` (60 s → 60000). Disable AFC on text-only calls via `AutomaticFunctionCallingConfig(disable=True)` to avoid the SDK AFC wrapper and warning.