# Item 4 Blind Model Comparison (`18` Tune Questions, `qfilter_v2` Top-5)

All gold pages present in top-5: `9/18`. Daily cap: `20` HTTP attempts/model/day incl. retries.
Blind grading page (gitignored): `data/model_blind_grading_18.html`. Unanswerable tests **not** run.

| Model | Attempted | Succeeded | Errors | Refusals | Auto-Correct | Mean / Median Latency | Calls Today |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-3.1-flash-lite` | `18` | `18` | `0` | `5` | `6/18` | `1472.9 / 1353.4 ms` | `18/20` |
| `gemini-helium` | `18` | `13` | `5` | `4` | `6/18` | `60102.0 / 61323.7 ms` | `18/20` |
| `gemini-4-hydrogen` | `18` | `17` | `1` | `8` | `7/18` | `23103.6 / 9405.5 ms` | `18/20` |
