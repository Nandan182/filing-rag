# Feature 2 Retrieval Ablations & Local Reranker (50 Tuning Questions Only)

Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (pinned `233902d25c440f23af6f7d6e94d2946bac0bee0a`, `safetensors`, `trust_remote_code=False`, candidate pool `30`, zero silent 512-token truncation).
Question-only filing filter diagnostics: `49/50` matched a company, gold doc inside predicted set `50/50`, fallback-to-all `1/50`, mean docs when filtered `1.71`.
No dataset text, evidence text, chunk text, or secrets are stored here. The 100 test questions were not run.

## Across All Filings (`scope=all` / question-text filter)

| Method | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Cand Hit (top-30) | Mean Latency | p95 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1000` | `0.0657` | `25/50` | `5/50` | `26/50` | `9/50` | — | `424.7 ms` | `649.7 ms` |
| `vector_exact` | `0.3000` | `0.2247` | `38/50` | `16/50` | `44/50` | `22/50` | `30/50` (`0.5900`) | `321.4 ms` | `392.4 ms` |
| `bm25` | `0.1200` | `0.0904` | `33/50` | `6/50` | `37/50` | `10/50` | — | `19.8 ms` | `26.0 ms` |
| `hybrid_rrf_1_1_kw` | `0.1800` | `0.1202` | `32/50` | `9/50` | `41/50` | `17/50` | — | `746.4 ms` | `1122.3 ms` |
| `weighted_rrf_2_1_kw` | `0.2300` | `0.1550` | `35/50` | `12/50` | `44/50` | `22/50` | — | `746.3 ms` | `1122.3 ms` |
| `weighted_rrf_3_1_kw` | `0.2200` | `0.1668` | `35/50` | `12/50` | `42/50` | `21/50` | — | `746.3 ms` | `1122.2 ms` |
| `weighted_rrf_1_1_bm25` | `0.1600` | `0.1241` | `39/50` | `8/50` | `44/50` | `13/50` | — | `341.4 ms` | `556.4 ms` |
| `weighted_rrf_2_1_bm25` | `0.2200` | `0.1636` | `38/50` | `12/50` | `47/50` | `23/50` | `33/50` (`0.6300`) | `341.5 ms` | `556.6 ms` |
| `weighted_rrf_3_1_bm25` | `0.2700` | `0.1646` | `36/50` | `15/50` | `46/50` | `22/50` | — | `341.4 ms` | `556.3 ms` |
| `vector_exact_qfilter` | `0.4200` | `0.3417` | `48/50` | `22/50` | `49/50` | `30/50` | `38/50` (`0.7500`) | `312.7 ms` | `404.4 ms` |
| `bm25_qfilter` | `0.1800` | `0.1315` | `48/50` | `9/50` | `50/50` | `21/50` | — | `2.6 ms` | `6.2 ms` |
| `weighted_rrf_2_1_bm25_qfilter` | `0.4300` | `0.2979` | `47/50` | `23/50` | `50/50` | `31/50` | `40/50` (`0.7800`) | `315.5 ms` | `407.2 ms` |
| `vector_exact+rerank` | `0.3000` | `0.1472` | `42/50` | `16/50` | `45/50` | `24/50` | `30/50` (`0.5900`) | `5277.6 ms` | `8557.8 ms` |
| `weighted_rrf_2_1_bm25+rerank` | `0.3200` | `0.1544` | `43/50` | `17/50` | `46/50` | `25/50` | `33/50` (`0.6300`) | `5927.7 ms` | `10761.8 ms` |
| `vector_exact_qfilter+rerank` | `0.4600` | `0.2863` | `49/50` | `24/50` | `49/50` | `30/50` | `38/50` (`0.7500`) | `4862.1 ms` | `8067.8 ms` |
| `weighted_rrf_2_1_bm25_qfilter+rerank` | `0.4400` | `0.2936` | `47/50` | `23/50` | `49/50` | `33/50` | `40/50` (`0.7800`) | `5222.5 ms` | `8824.7 ms` |

## Own Filing Only (`scope=own_filing`)

| Method | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Cand Hit (top-30) | Mean Latency | p95 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.3700` | `0.2462` | `50/50` | `19/50` | `50/50` | `25/50` | — | `301.4 ms` | `414.4 ms` |
| `vector_exact` | `0.5400` | `0.4194` | `50/50` | `28/50` | `50/50` | `35/50` | `44/50` (`0.8700`) | `287.8 ms` | `411.8 ms` |
| `bm25` | `0.3000` | `0.1703` | `50/50` | `15/50` | `50/50` | `23/50` | — | `2.1 ms` | `5.5 ms` |
| `weighted_rrf_2_1_bm25` | `0.5300` | `0.3749` | `50/50` | `28/50` | `50/50` | `34/50` | `44/50` (`0.8600`) | `290.1 ms` | `414.7 ms` |
| `vector_exact+rerank` | `0.5900` | `0.3926` | `50/50` | `30/50` | `50/50` | `35/50` | `44/50` (`0.8700`) | `4717.2 ms` | `8473.5 ms` |
| `weighted_rrf_2_1_bm25+rerank` | `0.5700` | `0.3789` | `50/50` | `29/50` | `50/50` | `35/50` | `44/50` (`0.8600`) | `6973.4 ms` | `14106.4 ms` |
