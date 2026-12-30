# Gemini Small-Sample, Own-Filing, Automatically Scored Comparison

Small-sample, own-filing, automatically scored comparison: `18` stratified tuning questions (`2` per company, `9` companies, `own_filing` top-5; `11/18` have all gold evidence pages in top-5, `7/18` do not). Identical retrieved pages and prompt per model; fallback disabled (`0` fallbacks, `0` model mismatches).
No question text, evidence text, answer text, or secrets are stored here.

| Model | Attempted | Succeeded | Correct | Citation Verified (all) | Refusals | Mean Latency | Errors (429 / 503 / Timeout / Other) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-helium` | `18` | `10` | `4/18` (`22.2%`) | `8/8` | `2` | `45957 ms` | `0` / `4` / `3` / `1` |
| `gemini-4-hydrogen` | `18` | `10` | `6/18` (`33.3%`) | `7/7` | `3` | `59572 ms` | `0` / `3` / `5` / `0` |
| `gemini-3.1-flash-lite` | `18` | `18` | `8/18` (`44.4%`) | `15/15` | `3` | `1967 ms` | `0` / `0` / `0` / `0` |
