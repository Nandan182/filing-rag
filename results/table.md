# Retrieval Evaluation Results

Contains aggregate scores only (no question text, evidence text, or chunk content).

## `tune` split — across all filings (`50` questions)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1000` | `0.0657` | `25/50` | `5/50` | `26/50` | `9/50` | `295.00 ms` | `0` |
| `vector_exact` | `0.3000` | `0.2247` | `38/50` | `16/50` | `44/50` | `22/50` | `157.95 ms` | `0` |
| `hybrid_rrf_k60` | `0.1800` | `0.1202` | `32/50` | `9/50` | `41/50` | `17/50` | `364.11 ms` | `0` |

## `tune` split — own filing only (`50` questions)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.3700` | `0.2462` | `50/50` | `19/50` | `50/50` | `25/50` | `69.33 ms` | `0` |
| `vector_exact` | `0.5400` | `0.4194` | `50/50` | `28/50` | `50/50` | `35/50` | `63.40 ms` | `0` |
| `hybrid_rrf_k60` | `0.4500` | `0.3506` | `50/50` | `24/50` | `50/50` | `35/50` | `110.20 ms` | `0` |

## `test` split — across all filings (`100` questions) (frozen baseline copied from existing JSON)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1400` | `0.1277` | `—` | `—` | `—` | `—` | `392.10 ms` | `0` |
| `vector_exact` | `0.3100` | `0.2583` | `—` | `—` | `—` | `—` | `299.80 ms` | `0` |
| `hybrid_rrf_k60` | `0.2200` | `0.1701` | `—` | `—` | `—` | `—` | `733.15 ms` | `0` |

## `tune` split — shared v2 question-only filter (`50` questions, frozen in `c8c0d4b`)

Filter: `47/50` matched (`mean 1.72` docs), `3/50` fallback-to-all (`2` `no_company_match`, `1` `requested_year_not_indexed`), `gold_doc_in_filter=50/50`.

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean / p95 Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.2800` | `0.1838` | `46/50` | `14/50` | `48/50` | `21/50` | `73.37 / 121.14 ms` | `0` |
| `vector_exact` | `0.4200` | `0.3417` | `48/50` | `22/50` | `49/50` | `30/50` | `63.48 / 137.14 ms` | `0` |
| `hybrid_rrf_k60` | `0.3400` | `0.2452` | `45/50` | `18/50` | `49/50` | `28/50` | `143.11 / 231.52 ms` | `0` |

## `test` split — shared v2 question-only filter (`100` questions, single frozen run after `c8c0d4b`)

Filter: `88/100` matched (`mean 1.35` docs), `12/100` fallback-to-all (`11` `no_company_match`, `1` `requested_year_not_indexed`), `gold_doc_in_filter=100/100`. No tuning performed after this run.

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean / p95 Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.2900` | `0.2246` | `90/100` | `32/100` | `92/100` | `42/100` | `86.44 / 239.98 ms` | `0` |
| `vector_exact` | `0.3950` | `0.3463` | `94/100` | `44/100` | `98/100` | `56/100` | `63.86 / 135.39 ms` | `0` |
| `hybrid_rrf_k60` | `0.3850` | `0.3216` | `95/100` | `45/100` | `96/100` | `59/100` | `154.88 / 361.94 ms` | `0` |

## `test` split — frozen `3g+3d` (`HyDE w=0.50` + `fin-stmt boost 0.06`, `qfilter_v2`, `100` questions, frozen in `27bdc5a`)

**Note:** `test` was evaluated twice before (`results/eval_test_baseline.json` and `results/eval_test_qfilter_v2.json`). This was the third `test` run (`100` approved `gemini-3.1-flash-lite` HyDE calls, `100/100` used, `0` fallbacks, `0` flagged, `0` hidden chars removed). No tuning was performed afterwards.

| Test Run | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean / p95 Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (`vector_exact`, unfiltered) | `0.3100` | `0.2583` | `—` | `—` | `—` | `—` | `299.80 / — ms` | `0` |
| `qfilter_v2` (`vector_exact`, `c8c0d4b`) | `0.3950` | `0.3463` | `94/100` | `44/100` | `98/100` | `56/100` | `63.86 / 135.39 ms` | `0` |
| **`3g+3d` (`HyDE w=0.50` + `boost 0.06`, `27bdc5a`)** | **`0.6900`** | **`0.5518`** | `93/100` | **`74/100`** | `96/100` | **`81/100`** | `370.69 / 492.85 ms` DB + `1,334.19 / 2,006.74 ms` HyDE | `0` |
