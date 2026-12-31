# Item 1A Risk Comparison v2 — Human Grading Summary (Counts Only)

No filing text, quotes, summaries, or grading notes are stored here — counts and IDs only.

- **Sample size:** `20` items (`seed=42`, excluding old `20` by passage text)
- **Raw model label grades:** `correct=11`, `wrong=7`, `unsure=2`, `ungraded=0` (`11/18` decided)
- **After verifier:** `2` downgraded to `unclear`, `2` non-downgraded `unsure`, **`11/16` decided items correct** (`wrong=5`)

## By Company

| Company | Correct | Wrong | Unsure | Ungraded |
| --- | --- | --- | --- | --- |
| `AMD` | `5` | `5` | `0` | `0` |
| `MSFT` | `4` | `2` | `1` | `0` |
| `NKE` | `2` | `0` | `1` | `0` |

## By Model Label (raw)

| Model Label | Correct | Wrong | Unsure | Ungraded |
| --- | --- | --- | --- | --- |
| `added` | `3` | `2` | `0` | `0` |
| `materially_changed` | `4` | `2` | `1` | `0` |
| `removed` | `1` | `1` | `0` | `0` |
| `unchanged` | `3` | `2` | `1` | `0` |

## By Verifier Final Label

| Final Label | Correct | Wrong | Unsure | Ungraded |
| --- | --- | --- | --- | --- |
| `added` | `3` | `0` | `0` | `0` |
| `materially_changed` | `4` | `2` | `1` | `0` |
| `removed` | `1` | `1` | `0` | `0` |
| `unchanged` | `3` | `2` | `1` | `0` |
| `unclear` | `0` | `2` | `0` | `0` |

## Verifier-Downgraded Items in Sample (IDs & Labels Only)

| ID | Company | Model Label | Final Label | Human Grade |
| --- | --- | --- | --- | --- |
| `MSFT:14` | `MSFT` | `added` | `unclear` | `wrong` |
| `AMD:23` | `AMD` | `added` | `unclear` | `wrong` |
