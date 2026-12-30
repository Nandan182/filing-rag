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
