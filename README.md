# filing-rag

Hybrid RAG page retrieval over SEC 10-K/10-Q filings using local `BAAI/bge-small-en-v1.5` embeddings (384-dim, pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `safetensors`, `trust_remote_code=False`) and Neon Postgres (`pgvector` + `tsvector`).

> **Step 1 scope:** download, parse, tokenizer-sized chunking with 1-based page numbers, local embeddings, three retrievers (**keyword baseline**, **exact vector**, **hybrid RRF `k=60`**), and page-level evaluation (`recall@5`, `MRR@10`, `doc@k`, `page@k`). No LLM answers or UI yet.

## Dataset Licence & Privacy

- Uses the open sample of **FinanceBench** (`150` questions, `84` referenced PDFs, `157.86 MB`).
- **Licence:** Hugging Face dataset card (`PatronusAI/financebench`) specifies **`cc-by-nc-4.0`** (noncommercial use only). GitHub root has no `LICENSE` file.
- **No dataset data is committed:** `data/`, PDFs, JSONL files, question text, and evidence text are excluded via `.gitignore` and never stored in Git.
- **Tracked `results/`:** contains IDs, 1-based page numbers, counts, rule labels, and aggregate scores only — never question text, evidence text, or chunk content.
- **Page indexing:** FinanceBench documents `evidence_page_num` as **0-indexed**; this repo normalizes page numbers to **1-based** (`evidence_page_num + 1`) and tests the conversion and PDF text alignment.

## Storage (Actual — Neon Free Tier: `1 GB` / project)

Without an HNSW index (exact cosine vector search), ingesting all `84` FinanceBench PDFs (`12,013` total PDF pages, `11,948` extracted non-empty pages, `26,086` chunks, `vector(384)` + `tsvector` GIN index):
- **Actual Neon database size:** **`146.41 MB`** (`14.6%` of the `1 GB` free tier)
- **Indexes on `chunks`:** `chunks_pkey`, `chunks_doc_name_page_num_chunk_index_key`, `chunks_tsv_gin_idx` (no HNSW/IVFFlat index)

## Retrieval & Split Design

- **Embedding model pinning:** `BAAI/bge-small-en-v1.5` pinned to commit `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, loaded with `model_kwargs={"use_safetensors": True}`, `trust_remote_code=False`, and the BGE query instruction prefix applied to queries only.
- **Chunking:** Sized with the `BAAI/bge-small-en-v1.5` tokenizer (`max_seq_length = 512`, `448` content tokens, `64` overlap). Verified across all `26,086` chunks: **`max_observed_chunk_tokens = 452`** (zero truncation).
- **Page numbering:** FinanceBench `evidence_page_num` (0-indexed) normalized to 1-based (`evidence_page_num + 1`). Verified against extracted PDF text: **`189/189` exact page matches** (`0` shifted `-1`, `0` shifted `+1`, `0` below threshold).
- **Keyword baseline (built first):** Safely parameterized **OR** `tsquery` built from Postgres `to_tsvector('english', %(query)s)` lexemes (never `websearch_to_tsquery`, which ANDs terms), ranked with length-normalized `ts_rank(..., 32)`.
- **Vector retrieval:** Exact cosine distance (`<=>`) over `pgvector` (no HNSW index, zero approximation noise).
- **Hybrid retrieval:** Reciprocal Rank Fusion (RRF) with `k=60` (`candidate_pages=100`) over keyword and vector page rankings.
- **Evaluation scopes:** supports both across-all-filings search (default) and own-filing restriction (`--scope own_filing` or `--scope both`) using static parameterized `doc_name` SQL queries.
- **Company-grouped split (`seed=42`):** Questions grouped strictly by company into **`50` tuning (`9` companies)** and **`100` final test (`23` companies)** questions — **zero company overlap**.

## Step 1 Baseline Results

Generated tables and per-question rank files live in [`results/table.md`](results/table.md), [`results/eval_tune.json`](results/eval_tune.json), [`results/ranks_tune.json`](results/ranks_tune.json), [`results/eval_test_baseline.json`](results/eval_test_baseline.json), and [`results/page_health.json`](results/page_health.json).

All runs queried Neon Postgres (`84` documents, `26,086` chunks, `146.41 MB`, `failed_or_partial_docs: []`, `0` query errors). No settings were tuned on the test split, and the `100` test questions were not re-run.

### Tuning Split — Across All Filings (`50` questions, `9` companies)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1000` | `0.0657` | `25/50` | `5/50` | `26/50` | `9/50` | `295.00 ms` | `0` |
| `vector_exact` | **`0.3000`** | **`0.2247`** | `38/50` | `16/50` | `44/50` | `22/50` | `157.95 ms` | `0` |
| `hybrid_rrf_k60` | `0.1800` | `0.1202` | `32/50` | `9/50` | `41/50` | `17/50` | `364.11 ms` | `0` |

### Tuning Split — Own Filing Only (`50` questions, `9` companies)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.3700` | `0.2462` | `50/50` | `19/50` | `50/50` | `25/50` | `69.33 ms` | `0` |
| `vector_exact` | **`0.5400`** | **`0.4194`** | `50/50` | `28/50` | `50/50` | `35/50` | `63.40 ms` | `0` |
| `hybrid_rrf_k60` | `0.4500` | `0.3506` | `50/50` | `24/50` | `50/50` | `35/50` | `110.20 ms` | `0` |

### Final Test Split — Across All Filings (`100` questions, `23` companies, copied from frozen baseline JSON)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1400` | `0.1277` | `—` | `—` | `—` | `—` | `392.10 ms` | `0` |
| `vector_exact` | **`0.3100`** | **`0.2583`** | `—` | `—` | `—` | `—` | `299.80 ms` | `0` |
| `hybrid_rrf_k60` | `0.2200` | `0.1701` | `—` | `—` | `—` | `—` | `733.15 ms` | `0` |

`doc@k` and `page@k` are marked `—` for the test split because the frozen baseline JSON predates those counters and the test split was intentionally not re-run.

### PDF Health Audit (`audit-pdfs`, read-only across `84` PDFs / `12,013` pages)

- **Failed or unparsed documents:** `0/84` (`ADOBE_2022_10K` and the `38` owner-permission-encrypted SEC PDFs parse cleanly with `cryptography==51.0.1` and empty-password `reader.decrypt("")`).
- **Low-text pages (`< 50` chars):** **`93`** (`65` empty `0`-char pages + `28` short pages); listed by `doc_name`, `page_num`, and `char_count` in [`results/page_health.json`](results/page_health.json).
- **Hidden Unicode / control characters:** `3` documents (`213` characters removed during parsing; `31` of `26,086` already-stored chunks in Neon contain `U+200E` or `U+009F` — stored chunks have not been rebuilt or re-embedded).
- **Prompt-injection rule matches:** `0` PDF pages, `0` stored chunks, `0` tuning queries.

**Key finding from the baseline:** `hybrid_rrf_k60` trailed `vector_exact` on both splits and scopes because `keyword_or` uses content-only `ts_rank(..., 32)` without IDF weighting or `doc_name` (company/period) indexing, so frequent filing words dilute rare terms and pull wrong pages into top RRF ranks. Restricting search to the question's own filing raises `vector_exact` `recall@5` from `0.3000` to `0.5400` (`MRR@10` from `0.2247` to `0.4194`), showing that both document selection and within-filing page ranking have clear headroom.

## Version 1: Cited Answers, Verification & Refusal

- **Tool-free Gemini REST client** (`src/filing_rag/answers.py`, stdlib `urllib.request`, `x-goog-api-key` header, redirects disabled, zero new packages).
- **Prompt isolation:** filing text is stripped of hidden/control/bidi chars, tag-escaped, wrapped in `<filing_page>` delimiters as untrusted data, and scanned for injection rules (rule IDs only).
- **Weak-evidence gate & citation verification:** refuses pre-LLM when top vector similarity `< 0.50`, validates strict JSON schema output, verifies every cited quote against its exact supplied 1-based page (`exact_substring` or `token_overlap >= 0.85`), and downgrades non-refusals with zero verified citations to refusal.
- **Default model order (configurable via `GEMINI_MODEL_ORDER`):** **`gemini-3.1-flash-lite` → `gemini-4-hydrogen`** (`gemini-helium` removed). Every fallback event and `model_used` is logged.

### Model Selection — Small-Sample, Own-Filing, Automatically Scored Comparison

Evaluated `18` stratified tuning questions (`2` per company, `9` companies, `seed=42`, `own_filing` top-5; `11/18` had all gold evidence pages in top-5, `7/18` did not) with identical retrieved pages and prompt, fallback disabled (`0` fallbacks, `0` model mismatches). Results are automatically scored (numeric w/ scale tolerance, leading yes/no, token F1); full details in [`results/model_comparison.md`](results/model_comparison.md) and [`results/model_comparison.json`](results/model_comparison.json).

| Model | Attempted | Succeeded | Correct (of 18) | Citations Verified (all) | Refusals (Model / Citation Check) | Mean / Median Latency | Errors (`429` / `503` / Timeout / Other) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-helium` (removed) | `18` | `10` (`55.6%`) | `4/18` (`22.2%`) | `8/8` | `2` / `0` | `45,957 / 45,206 ms` | `0` / `4` / `3` / `1` |
| `gemini-4-hydrogen` (fallback) | `18` | `10` (`55.6%`) | `6/18` (`33.3%`) | `7/7` | `3` / `0` | `59,572 / 75,716 ms` | `0` / `3` / `5` / `0` |
| `gemini-3.1-flash-lite` (default) | `18` | **`18` (`100%`)** | **`8/18` (`44.4%`)** | **`15/15`** | `3` / `0` | **`1,967 / 1,704 ms`** | **`0` / `0` / `0` / `0`** |

- Head-to-head on the `10` shared succeeded questions: `gemini-helium` vs `gemini-3.1-flash-lite` = `4 vs 5` (`gold_present(6)`: `4 vs 4`); `gemini-4-hydrogen` vs `gemini-3.1-flash-lite` = `6 vs 4` (`gold_present(6)`: `5 vs 3`).
- `gemini-3.1-flash-lite` was chosen as primary because both higher models hit a `44.4%` error rate (`503`/timeout), `45–76 s` median latency, and a `20 RPD` free-tier cap (vs `500 RPD` for `flash-lite`). `gemini-4-hydrogen` is kept as fallback; `gemini-helium` was removed.
- **Unanswerable refusal evaluation (`10` easy synthetic questions, [`results/refusal_eval.json`](results/refusal_eval.json)):** `1/10` blocked by `similarity_threshold` (`< 0.50`), `9/10` refused by `gemini-3.1-flash-lite`, `0/10` downgraded by `citation_check`, `0/10` not refused.
- **Hard unanswerable refusal evaluation (`10` covered-company unreported-metric questions verified absent in Neon, [`results/hard_refusal_eval.json`](results/hard_refusal_eval.json)):** `0/10` blocked by `similarity_threshold` (`0.665–0.736`), `10/10` refused by `gemini-3.1-flash-lite`, `0/10` downgraded by `citation_check`, `0/10` not refused.

## Feature 2: Local Reranker & Retrieval Ablations (50 Tuning Questions Only)

Tested separately without re-embedding, schema changes, or new Python packages ([`results/rerank_ablations.md`](results/rerank_ablations.md), [`results/rerank_ablations.json`](results/rerank_ablations.json)). The `100` test questions were not run.

- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (pinned `233902d25c440f23af6f7d6e94d2946bac0bee0a`, `safetensors`, `trust_remote_code=False`, candidate pool `30`). Long `(query + chunk)` pairs (`199–233` chunks split per run) are scored via overlapping `<= 512`-token windows with `max_pair_tokens_seen = 512` (zero silent truncation).
- **Question-only filing filter** (`infer_target_docs_from_question()`, using question text only): matched `49/50` companies (`1/50` fallback-to-all), gold doc in predicted set `50/50`, mean `1.71` docs when filtered.

| Scope | Method | `recall@5` | `MRR@10` | `page@5` | Cand Hit (top-30) | Mean / p95 Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `all` | `vector_exact` | `0.3000` | `0.2247` | `16/50` | `30/50` (`0.59`) | `321 / 392 ms` |
| `all` | `bm25` | `0.1200` | `0.0904` | `6/50` | — | `20 / 26 ms` |
| `all` | `weighted_rrf_2_1_bm25` | `0.2200` | `0.1636` | `12/50` | `33/50` (`0.63`) | `342 / 557 ms` |
| `all` | `vector_exact+rerank` | `0.3000` | `0.1472` | `16/50` | `30/50` (`0.59`) | `5,278 / 8,558 ms` |
| `all` | `weighted_rrf_2_1_bm25+rerank` | `0.3200` | `0.1544` | `17/50` | `33/50` (`0.63`) | `5,928 / 10,762 ms` |
| `qfilter` | `vector_exact_qfilter` | `0.4200` | **`0.3417`** | `22/50` | `38/50` (`0.75`) | `313 / 404 ms` |
| `qfilter` | `weighted_rrf_2_1_bm25_qfilter` | `0.4300` | `0.2979` | `23/50` | `40/50` (`0.78`) | `316 / 407 ms` |
| `qfilter` | `vector_exact_qfilter+rerank` | **`0.4600`** | `0.2863` | `24/50` | `38/50` (`0.75`) | `4,862 / 8,068 ms` |
| `own_filing` | `vector_exact` | `0.5400` | **`0.4194`** | `28/50` | `44/50` (`0.87`) | `288 / 412 ms` |
| `own_filing` | `vector_exact+rerank` | **`0.5900`** | `0.3926` | `30/50` | `44/50` (`0.87`) | `4,717 / 8,473 ms` |

- **Retrieval default in `answer`:** uses `vector_exact` with the **question-only company/year filter** (`infer_target_docs_from_question()`, wired in `cli.py`, opt-out via `--no-question-filter`). Risky bare aliases (`"block"`, `"square"`, `"ko"`, `"aes"`) were removed or restricted to unambiguous/case-sensitive forms, and the filter falls back to all filings whenever no company matches, multiple companies match ambiguously, or the requested year is not indexed.
- **Re-measured `vector_exact_qfilter` on the `50` tuning questions ([`results/qfilter_v2_tune.json`](results/qfilter_v2_tune.json)):** `47/50` matched, `3/50` fallback-to-all (`2` `no_company_match`, `1` `requested_year_not_indexed`), gold doc in filter `50/50`, mean `1.72` docs, **`recall@5 = 0.4200`**, **`MRR@10 = 0.3417`**, `doc@5 = 48/50`, `page@5 = 22/50`, `doc@10 = 49/50`, `page@10 = 30/50`, `434 ms` mean / `613 ms` p95.
- **MS MARCO reranker (`src/filing_rag/rerank.py`):** **kept off by default** (not wired into `answer`) because it hurt `MRR@10` on 5/6 pools (`0.2247 → 0.1472` unfiltered, `0.3417 → 0.2863` with `qfilter`) and inflated p95 latency `20–34×` (`8.1–14.1 s`).

## Feature 3: SEC XBRL Company Facts Verification

- Implemented in [`src/filing_rag/xbrl.py`](src/filing_rag/xbrl.py) and CLI command `verify-xbrl` (stdlib only — zero new packages, zero schema changes).
- **Fair access & caching:** uses only `https://www.sec.gov/files/company_tickers.json` and `https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json` with a validated `SEC_USER_AGENT` from `.env` (never printed), HTTPS allowlist, redirects disabled, response byte caps, `<= 2 req/s` (`0.5 s` min interval), and local cache in gitignored `data/sec_cache/`.
- **Strict matching:** resolves company CIK, explicit US-GAAP concept mapping, exact unit key (`USD`, `USD/shares`, `shares`), and **exact period dates (`start` and `end`, plus day-length validation for annual/quarterly duration vs instant facts)** — **never** relies on `fy`/`fp` fields (which label the filing, not the comparative period).
- **Explicit outcomes:** returns `"match"`, `"mismatch"`, or `"not_checkable"` (never treats unchecked or failed lookups as verified).
- **Connected to `answer`:** the answer JSON emits structured `numeric_claims`, validated strictly as untrusted input. A claim is checked against SEC XBRL **only** when its number appears in both the answer text and a verified cited page; SEC/XBRL errors never break the answer (opt-out via `--no-xbrl`).
- **Scope warning:** a **`"match"`** means only that the stated number agrees with SEC XBRL Company Facts for that exact company, concept, unit, and period — **not** that the whole answer (reasoning, narrative, comparisons, or other figures) is correct.
- **Live check ([`results/xbrl_live_check.json`](results/xbrl_live_check.json)):** `4` `match` (Microsoft FY2023 revenue/assets, Nike FY2023 revenue, AMD 53-week FY2022 `2021-12-26`–`2022-12-31` revenue), `1` `mismatch` (intentional wrong revenue), `5` `not_checkable` (wrong AMD start date `2022-01-01`, `EUR` unit mismatch, unmapped ratio `gross_margin_pct`, unknown company `spacex`, wrong Microsoft calendar period).

## Citation Rules: PDF vs HTML Filings

- **PDF filings (existing `84`-filing FinanceBench corpus in `documents` / `chunks`):** cite **1-based PDF page numbers** (`doc_name`, `page_num`, verbatim `quote`).
- **HTML (iXBRL) filings (newer SEC EDGAR filings in separate `edgar_documents` / `edgar_chunks` tables):** cite **sections** (`doc_name`, `section_id`, `section_heading`, `anchor_id`, `block_index`, `char_start`–`char_end`, verbatim `quote`) — **never invented page numbers**.

## Feature 3 Close-Out

- **MGM live claim re-check (`0` model calls):** `financebench_id_00407` claimed `MGM Resorts International` `total_assets = $416,420,000` (`instant` `2023-06-30`). After fixing `resolve_cik()` to match exact normalized SEC legal titles (`CIK 0000789570`), SEC XBRL `Assets` (Form `10-Q`, filed `2023-08-02`) reports **`$42,905,829,000`** → **`mismatch` (`rel_diff = 0.9903`, `99.03%` off)**. The claimed figure is wrong for consolidated total assets.
- **Tightened small-value matching:** removed loose blanket epsilons (`0.05` in `answers.py` `_numbers_match()` and `0.01` for `USD/shares` in `xbrl.py`). Now uses strict relative tolerance (`1.5%` / `1.0%`), allowing `<= 0.005` half-cent rounding only when magnitude `>= 0.50`.
- **Full `answer` CLI live `match` (`1/5` attempts used, `gemini-3.1-flash-lite`):** Microsoft FY2023 revenue (`2022-07-01`–`2023-06-30`) returned **`"match"`** (`$211,915,000,000`, `rel_diff = 0.0`, `MICROSOFT_2023_10K` p.`95` `exact_substring`, `1.36 s`).

## Feature 4: Newer SEC EDGAR HTML Filings (Isolated Tables)

- Downloaded and ingested the latest `10-K` and `10-Q` HTML (iXBRL) filings for **Microsoft (`MSFT`), AMD (`AMD`), and Nike (`NKE`)** (`6` filings, `1,087` chunks, SHA-256 recorded, cached in gitignored `data/edgar_cache/`).
- Stored in **separate** `edgar_documents` and `edgar_chunks` tables (no `page_num` column). Original `84`-filing tables are untouched (`documents = 84`, `chunks = 26,086`). Actual Neon DB size: **`153.59 MB`** (`+7.18 MB`, `21.9%` of the `700 MB` stop guard).
- **Untrusted HTML safety:** drops `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, `<iframe>`, `<object>`, `<embed>`, `<head>`, iXBRL `<ix:header>`/`<ix:hidden>`, `hidden`/`aria-hidden`/`display:none`/`visibility:hidden`/`opacity:0`/`font-size:0` elements, and comments; strips hidden Unicode chars; flags injection-like text by rule ID only (`0` flagged across the `6` filings); enforces `30 MB` size cap and `60 s` parse-time limit. Every section quote is verified against its cited section; zero verified citations forces refusal.
- **Heading spot-check ([`results/edgar_ingest_report.json`](results/edgar_ingest_report.json)):**
  - `NKE_20260531_10K_EDGAR` (`23` sections), `NKE_20260831_10Q_EDGAR` (`11` sections): parsed cleanly.
  - `AMD_20251227_10K_EDGAR` (`24` sections): mostly clean (`1` stray `item_6` = `981` chars before `PART I`).
  - `AMD_20260926_10Q_EDGAR` (`5` sections): **parsed poorly** — `Part I` Items `1–4` headings were missed (`101 KB` merged under a stray `item_5`).
  - `MSFT_20260630_10K_EDGAR` (`137` sections, `30` `< 150` chars) and `MSFT_20260930_10Q_EDGAR` (`75` sections, `13` `< 150` chars): **parsed poorly** — non-link TOC rows and repeated running `Item` headers over-split sections (`p4_item_15_7`, `p2_item_6_2`).

- **Heading fix & previous-year `10-K` ingestion:**
  - Tightened the HTML heading splitter in `src/filing_rag/edgar.py` (rejects bare non-link TOC rows and repeated running headers, handles pipe-separated table-cell headings and `[RESERVED]` titles, and deduplicates repeated `Signatures`).
  - Re-ingested and re-embedded **only** the three filings that previously parsed badly (`results/edgar_ingest_report.json`): `MSFT_20260630_10K_EDGAR` (`137 → 24` sections, `230` chunks), `MSFT_20260930_10Q_EDGAR` (`75 → 10` sections, `140` chunks), and `AMD_20260926_10Q_EDGAR` (`5 → 10` sections, `138` chunks) — `edgar_chunks = 1,010` across the `6` latest filings.
  - Downloaded and ingested the previous year's `10-K` for all three companies (`results/edgar_prev_10k_report.json`, `24` clean sections each, `0` flagged): `MSFT_20250630_10K_EDGAR` (`225` chunks, `Item 1A = 68,858` chars), `AMD_20241228_10K_EDGAR` (`215` chunks, `Item 1A = 125,989` chars), and `NKE_20250531_10K_EDGAR` (`216` chunks, `Item 1A = 96,805` chars).
  - Current isolated totals: `edgar_documents = 9`, `edgar_chunks = 1,666`, Neon DB size **`157.55 MB`** (`22.5%` of the `700 MB` stop guard). Original `documents = 84` and `chunks = 26,086` remain untouched.

## Feature 5: Year-to-Year Item 1A Risk Factor Comparison (Local Matching Complete)

- Implemented [`src/filing_rag/risk_diff.py`](src/filing_rag/risk_diff.py) with order-invariant whole-section matching against the entire other `Item 1A`, strict quote verification (`exact_substring` or single-passage containment, never whole-document bag-of-words), whole-other-`Item 1A` absence guards for `added`/`removed`, `<prev_risk>`/`<curr_risk>` tag escaping, and rule-ID-only injection flagging.
- Ran **local matching only** (`results/risk_diff_local_summary.json`, pinned `BAAI/bge-small-en-v1.5`, zero Gemini calls made yet):
  - `MSFT` (`MSFT_20250630_10K_EDGAR` vs `MSFT_20260630_10K_EDGAR`): `81 / 98` passages (`67 / 67` unchanged), **`34` candidates** (`11` added, `3` removed, `20` materially changed).
  - `AMD` (`AMD_20241228_10K_EDGAR` vs `AMD_20251227_10K_EDGAR`): `141 / 145` passages (`120 / 121` unchanged), **`33` candidates** (`10` added, `9` removed, `14` materially changed).
  - `NKE` (`NKE_20250531_10K_EDGAR` vs `NKE_20260531_10K_EDGAR`): `121 / 118` passages (`103 / 104` unchanged), **`18` candidates** (`4` added, `4` removed, `10` materially changed).
- Ran all **`85`** candidates on **`gemini-3.1-flash-lite`** only (`allow_fallback=False`, `4.5 s` min spacing, max `14` requests in any `60 s` window, max `2` retries, checkpointed per call; [`results/risk_diff_summary.md`](results/risk_diff_summary.md), [`results/risk_diff_summary.json`](results/risk_diff_summary.json)):
  - **Overall (`85` candidates, `88` HTTP attempts, `3` retries, `0` failed, `0` refused, `0` flagged):** `added = 14`, `removed = 12`, `materially_changed = 42`, `unchanged = 1`, `unclear = 16` (`0` model-returned / **`16` unverified downgrades**).
  - **Why the whole-section guard mattered:** `15` of the `16` downgrades caught quotes claimed as `added` or `removed` that actually existed inside the other year's `Item 1A` (including `1.00` verbatim matches — e.g., all `4` Nike `added` and `3/4` Nike `removed` claims); `1` AMD `materially_changed` item lacked verified quotes on both sides.
  - **Per company:**
    - `MSFT` (`34`): `added=6`, `removed=2`, `materially_changed=20`, `unchanged=0`, `unclear=6` (`6` unverified), `refused=0`, `failed=0`.
    - `AMD` (`33`): `added=8`, `removed=9`, `materially_changed=13`, `unchanged=0`, `unclear=3` (`3` unverified), `refused=0`, `failed=0`.
    - `NKE` (`18`): `added=0`, `removed=1`, `materially_changed=9`, `unchanged=1`, `unclear=7` (`7` unverified), `refused=0`, `failed=0`.
  - **Manual grading:** all `85` items (`84` non-`unchanged`) with side-by-side passages (plus nearest other-filing passage when one side was absent) are written to gitignored `data/risk_review_items.json`, with **`20` random items (`seed=42`, stratified across companies and labels: `MSFT=8, AMD=7, NKE=5`; `added=4, removed=5, materially_changed=5, unclear=5, unchanged=1`)** marked for grading.

## Security Controls & CI

- Secrets (`DATABASE_URL`) only from environment / gitignored `.env`; SSL (`sslmode=require`) enforced for Neon.
- Parameterized SQL exclusively (`psycopg`); zero string interpolation of untrusted text (separate static SQL queries for optional `doc_name` restriction).
- Document text and query text treated strictly as untrusted data: hidden/control/bidi Unicode stripping, heuristic prompt-injection flagging (rule IDs only), and limits on PDF size (`25 MB`), page count (`1000`), per-page text (`200,000` chars), parse time (`60 s` default), and query length (`2,000` chars).
- Download host allowlist (`https://raw.githubusercontent.com`), no redirects, per-file and total size caps, `%PDF-` magic check, and SHA-256 verification against a local manifest.
- Embedding model pinned to commit SHA `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` with `use_safetensors=True` and `trust_remote_code=False`.
- SHA-256 hash-locked dependencies:
  - [`requirements-ci.lock`](requirements-ci.lock): minimal CI packages (`pytest`, `ruff`, and module-load imports; no dataset, DB, or `torch`).
  - [`requirements-torch-cpu.lock`](requirements-torch-cpu.lock): CPU-only `torch` from PyTorch's CPU wheel index (single index per file).
  - [`requirements.lock`](requirements.lock): full runtime + dev PyPI packages.
- GitHub Actions workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `ruff check .`, `ruff format --check .`, and `pytest -q` with `permissions: contents: read`, `persist-credentials: false`, and SHA-pinned actions.

## Status

Features 1–5 complete (`documents=84`, `chunks=26,086` untouched; `edgar_documents=9`, `edgar_chunks=1,666`, `157.55 MB`; Feature 5 `85/85` `gemini-3.1-flash-lite` calls succeeded, `16` downgraded by whole-section/quote checks, `20`-item grading sample staged in gitignored `data/risk_review_items.json`). See [PROJECT_LOG.md](PROJECT_LOG.md).
