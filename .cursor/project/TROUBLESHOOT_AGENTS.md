## 2026-12-04 — Gemini live run: instant HTTP timeouts

**Framework(s):** unknown (Python harness, google-genai)
**Cloud Service(s):** Google Gemini API (AI Studio)
**Language(s):** Python 3
**Issue:** Live `runner.py` logged 100/100 runs with 0 verified, 0 tokens; `runs.jsonl` errors were `The read operation timed out` and SSL handshake timeouts (~300–380 ms latency).
**Solution:** `HttpOptions.timeout` in google-genai is **milliseconds**, not seconds. `gemini_service` passed `60` meaning 60 ms. Convert with `request_timeout_ms(timeout_s)` (60 s → 60000). Disable AFC on text-only calls via `AutomaticFunctionCallingConfig(disable=True)` to avoid the SDK AFC wrapper and warning.