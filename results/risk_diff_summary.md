# Feature 5: Year-to-Year Item 1A Risk Factor Comparison

Model: `gemini-3.1-flash-lite` (fallback disabled, tool-free, `<15 RPM` rate-limited, max `2` retries, checkpointed after every call).
No filing text, quotes, or summaries are committed. Full side-by-side excerpts and the marked `20`-item grading sample live in gitignored `data/risk_review_items.json`.

| Company | Prev 10-K | Curr 10-K | Candidates | `added` | `removed` | `materially_changed` | `unchanged` | `unclear` (model / unverified) | `refused` | `failed` | Non-Unchanged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MSFT` | `MSFT_20250630_10K_EDGAR` | `MSFT_20260630_10K_EDGAR` | `34` | `6` | `2` | `20` | `0` | `6` (`0` / `6`) | `0` | `0` | `34` |
| `AMD` | `AMD_20241228_10K_EDGAR` | `AMD_20251227_10K_EDGAR` | `33` | `8` | `9` | `13` | `0` | `3` (`0` / `3`) | `0` | `0` | `33` |
| `NKE` | `NKE_20250531_10K_EDGAR` | `NKE_20260531_10K_EDGAR` | `18` | `0` | `1` | `9` | `1` | `7` (`0` / `7`) | `0` | `0` | `17` |
| **Total** | — | — | **`85`** | **`14`** | **`12`** | **`42`** | **`1`** | **`16`** (`0` / `16`) | **`0`** | **`0`** | **`84`** |

- **HTTP attempts / retries:** `88` / `3` (max requests in any 60s window this run: `14`).
- **Latency (succeeded):** mean `2734.31 ms`, median `1666.85 ms`.
- **Flagged candidates (rule IDs only):** `0`.
- **User grading sample (`seed=42`):** `20` items in `data/risk_review_items.json` (`by_company={'AMD': 7, 'MSFT': 8, 'NKE': 5}`, `by_label={'added': 4, 'materially_changed': 5, 'removed': 5, 'unchanged': 1, 'unclear': 5}`).
