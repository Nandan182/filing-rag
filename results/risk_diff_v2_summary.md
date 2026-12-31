# Feature 5 v2: Year-to-Year Item 1A Risk Factor Comparison

Model: `gemini-3.1-flash-lite` (fallback disabled, similarity downgrade kept, tool-free, `<15 RPM` rate-limited, max `2` retries, checkpointed after every call).
No filing text, quotes, or summaries are committed. Full side-by-side excerpts and the fresh `20`-item grading sample (excluding the old `20` by passage text) live in gitignored `data/risk_review_items_v2.json`.

| Company | Prev 10-K | Curr 10-K | Candidates | `added` | `removed` | `materially_changed` | `unchanged` | `unclear` (model / unverified) | `refused` | `failed` | Non-Unchanged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MSFT` | `MSFT_20250630_10K_EDGAR` | `MSFT_20260630_10K_EDGAR` | `29` | `2` | `0` | `18` | `7` | `2` (`0` / `2`) | `0` | `0` | `22` |
| `AMD` | `AMD_20241228_10K_EDGAR` | `AMD_20251227_10K_EDGAR` | `31` | `5` | `3` | `14` | `8` | `1` (`0` / `1`) | `0` | `0` | `23` |
| `NKE` | `NKE_20250531_10K_EDGAR` | `NKE_20260531_10K_EDGAR` | `4` | `0` | `0` | `1` | `3` | `0` (`0` / `0`) | `0` | `0` | `1` |
| **Total** | — | — | **`64`** | **`7`** | **`3`** | **`33`** | **`18`** | **`3`** (`0` / `3`) | **`0`** | **`0`** | **`46`** |

- **HTTP attempts / retries:** `64` / `0` (max requests in any 60s window this run: `14`).
- **Latency (succeeded):** mean `1275.7 ms`, median `1259.38 ms`.
- **Flagged candidates (rule IDs only):** `0`.
- **Excluded old-20 overlap / fresh pool:** `16` / `48`.
- **Fresh grading sample (`seed=42`):** `20` items (`by_company={'AMD': 10, 'MSFT': 7, 'NKE': 3}`, `by_label={'added': 3, 'materially_changed': 7, 'removed': 2, 'unchanged': 6, 'unclear': 2}`).
