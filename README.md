# filing-rag

Hybrid RAG retrieval, cited answering, SEC XBRL number verification, and `Item 1A` risk-factor comparison over SEC `10-K` / `10-Q` filings using local `BAAI/bge-small-en-v1.5` embeddings (`384`-dim, pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `safetensors`, `trust_remote_code=False`) and Neon Postgres (`pgvector` exact cosine scan + `tsvector` GIN).

## Dataset Licence & Privacy

- Uses the open sample of **FinanceBench** (`150` questions, `84` referenced PDFs, `157.86 MB`).
- **Licence:** Hugging Face dataset card (`PatronusAI/financebench`) specifies **`cc-by-nc-4.0`** (noncommercial use only).
- **No dataset text or secrets committed:** `data/`, PDFs, JSONL files, backups, `threat-model/`, `.env`, question text, evidence text, HyDE text, and model answers are excluded via `.gitignore`.
- **Tracked `results/`:** contains IDs, document names, 1-based page numbers (or section IDs), counts, rule IDs, and aggregate scores only.
- **Citation rules:** PDF filings (`documents` / `chunks`) cite **1-based PDF page numbers** (`evidence_page_num + 1`, verified `189/189` exact alignment). HTML/iXBRL SEC EDGAR filings (`edgar_documents` / `edgar_chunks`) cite **sections** (`section_id`, `section_heading`, `anchor_id`, `block_index`, `char_start`–`char_end`, verbatim quote) — **never invented page numbers**.

## Storage & Database Privileges (Neon Free Tier: `1 GB` / project, `700 MB` stop guard)

- **PDF benchmark corpus (`documents` / `chunks`):** `84` documents, `12,013` pages, `26,086` chunks (`max_observed_chunk_tokens = 452 <= 512`, zero truncation). All `31` stored chunks that originally contained hidden characters (`226` `U+200E` / `U+009F` occurrences across `CORNING_2020_10K`, `CORNING_2021_10K`, `JPMORGAN_2022_10K`) were backed up locally and re-sanitized/re-embedded (`0` remaining).
- **Isolated EDGAR HTML corpus (`edgar_documents` / `edgar_chunks`):** `9` filings (`MSFT`, `AMD`, `NKE`: latest `10-K`, latest `10-Q`, previous-year `10-K`), `1,668` chunks (`1,012` across the `6` latest filings in [`results/edgar_ingest_report.json`](results/edgar_ingest_report.json); `656` across the `3` previous-year `10-K`s in [`results/edgar_prev_10k_report.json`](results/edgar_prev_10k_report.json)).
- **Separate ablation table (`chunks_prefixed_bge_small`):** `9,124` prefixed vectors (`28` `tune`-company docs from the `3a` experiment; `chunks` was never overwritten and `answer` does not query this table).
- **Current Neon DB size:** **`175.09 MB`** (`25.0%` of the `700 MB` stop guard).
- **Read-only role (`DATABASE_READONLY_URL`):** `eval`, `answer`, `edgar-answer`, and `compare-models` require the `SELECT`-only Neon role `filing_rag_ro` (`rolsuper=False`, `rolcreatedb=False`, `rolcreaterole=False`, `rolbypassrls=False`; `INSERT`/`UPDATE`/`DELETE`/`CREATE TABLE` blocked). Owner `DATABASE_URL` is reserved for `ingest` and `edgar-ingest`.
- **Indexes:** `chunks_pkey`, `chunks_doc_name_page_num_chunk_index_key`, `chunks_tsv_gin_idx`, `edgar_chunks_pkey`, `edgar_chunks_doc_name_section_id_chunk_index_key`, `edgar_chunks_tsv_gin_idx` (no HNSW/IVFFlat index).

## Retrieval Results

Company-grouped split (`seed=42`): **`50` tuning (`9` companies)** and **`100` final test (`23` companies)**, zero company overlap. Full tables and per-question rank files live in [`results/table.md`](results/table.md).

### `tune` Split Progression & Ablations (`50` questions)

| Experiment (`tune`, `qfilter_v2` unless noted) | `recall@5` | `MRR@10` | `doc@5` / `page@5` | Decision |
| --- | --- | --- | --- | --- |
| Step 1 unfiltered `keyword_or` / `vector_exact` / `hybrid_rrf_k60` | `0.1000` / `0.3000` / `0.1800` | `0.0657` / `0.2247` / `0.1202` | `38/50` / `16/50` (vector) | Baseline |
| Own-filing `vector_exact` | `0.5400` | `0.4194` | `50/50` / `28/50` | Upper ref |
| `qfilter_v2` baseline (`vector_exact`, `c8c0d4b`) | `0.4200` | `0.3417` | `48/50` / `22/50` | Kept |
| `3a` prefixed `bge-small` (standalone, `50` w/ `3` fallback) | `0.4700` | `0.3623` | `46/50` / `25/50` | Standalone pass |
| `3b` `pypdf` layout tables (`272` dense-table top-30 pages) | `0.4700` | `0.3620` | `49/50` / `25/50` | Standalone pass |
| `3c` whole-page pooling (`alpha=0.3 / 0.5 / 0.7 / 1.0`) | `0.4400` / `0.3500` / `0.3500` / `0.3300` | `0.3421` / `0.3193` / `0.3024` / `0.2604` | — | **Rejected** |
| `3d` fin-statement page boost (`0.06`, metric q only) | `0.4700` | `0.3718` | `49/50` / `25/50` | Standalone pass |
| `3e` `BAAI/bge-base-en-v1.5` (`768`-dim) | — | — | — | **Skipped** (~90–100 min CPU) |
| `3f` `BAAI/bge-reranker-base` (sliding windows, `p95=73.3 s`) | `0.3400` | `0.2004` | `49/50` / `18/50` | **Rejected** |
| `3g` HyDE (`gemini-3.1-flash-lite`, `w=0.50`, `50/50` cached) | `0.6500` | `0.4952` | `48/50` / `34/50` | **Kept** |
| **`3g + 3d` (`HyDE w=0.50` + `boost 0.06`)** | **`0.6700`** | **`0.5057`** | `48/50` / `35/50` | **Kept** (`+0.0200` / `+0.0105` vs `3g`) |
| `3g + 3d + 3a` (`+ prefixed bge-small`) | `0.6300` | `0.4716` | `48/50` / `32/50` | **Rejected** (`-0.0400` / `-0.0341`) |
| `3g + 3d + 3a + 3b` (`+ layout tables`) | `0.6000` | `0.4672` | `49/50` / `31/50` | **Rejected** (`-0.0300` / `-0.0044`) |
| `3g + 3d + 3b` (ref without `3a`) | `0.6500` | `0.5193` | `49/50` / `33/50` | **Rejected** (`-0.0200` `recall@5`) |

Earlier MS MARCO reranker ablations (`cross-encoder/ms-marco-MiniLM-L-6-v2`, pinned `233902d25c440f23af6f7d6e94d2946bac0bee0a`, [`results/rerank_ablations.md`](results/rerank_ablations.md)) hurt `MRR@10` on `5/6` pools (`0.3417 → 0.2863` on `qfilter`) and raised p95 latency to `8.1–14.1 s`; **`src/filing_rag/rerank.py` remains off by default**. Both `src/filing_rag/experiments.py` (`3d`) and `src/filing_rag/hyde.py` (`3g`) use only the question text and retrieved page text (zero dataset labels).

### `test` Split Results (`100` questions, `23` unseen companies)

> **Evaluation disclosure:** The `test` split was **evaluated twice before** ([`results/eval_test_baseline.json`](results/eval_test_baseline.json) and [`results/eval_test_qfilter_v2.json`](results/eval_test_qfilter_v2.json)). The frozen `3g+3d` run ([`results/eval_test_3g_3d.json`](results/eval_test_3g_3d.json), SHA-256 frozen at `27bdc5a` in [`results/frozen_3g_3d_config.json`](results/frozen_3g_3d_config.json)) is the **third** `test` evaluation. No tuning was performed afterwards.

| Test Run | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean / p95 Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Baseline (`vector_exact`, unfiltered) | `0.3100` | `0.2583` | `—` | `—` | `—` | `—` | `299.80 / — ms` | `0` |
| 1. Baseline (`keyword_or` / `hybrid_rrf_k60`) | `0.1400` / `0.2200` | `0.1277` / `0.1701` | `—` | `—` | `—` | `—` | `392.10` / `733.15 ms` | `0` |
| 2. `qfilter_v2` (`vector_exact`, `c8c0d4b`) | `0.3950` | `0.3463` | `94/100` | `44/100` | `98/100` | `56/100` | `63.86 / 135.39 ms` | `0` |
| 2. `qfilter_v2` (`keyword_or` / `hybrid_rrf_k60`) | `0.2900` / `0.3850` | `0.2246` / `0.3216` | `90/100` / `95/100` | `32/100` / `45/100` | `92/100` / `96/100` | `42/100` / `59/100` | `86.44` / `154.88 ms` | `0` |
| **3. `3g+3d` (`HyDE w=0.50` + `boost 0.06`, `27bdc5a`)** | **`0.6900`** | **`0.5518`** | `93/100` | **`74/100`** | `96/100` | **`81/100`** | `370.69 / 492.85 ms` DB + `1,334.19 / 2,006.74 ms` HyDE | `0` |

- `3g+3d` HyDE stats on `test`: `100/100` calls succeeded (`0` fallbacks, `0` flagged, `0` hidden chars removed).
- Filter stats matched `qfilter_v2` (`88/100` matched, `12/100` fallback-to-all, `gold_doc_in_filter=100/100`, `mean 1.35` docs). Note: `eval_test_3g_3d.json` recorded `fallback_reasons: {"unknown": 12}` because the evaluation script read key `reason` instead of `fallback_reason` (the underlying `12` fallbacks are unchanged from `qfilter_v2`).
- Because `0.6900 > 0.395` and `0.5518 >= 0.3463`, **`3g+3d` is wired into `answer`** (opt-out `--no-hyde`). HyDE output is treated as untrusted (`strip_hidden_chars`, NUL removal, `1,500`-char cap, injection rule flagging by ID only, embedding-only and never placed into the answer prompt, SQL, or stdout). If HyDE fails, `answer` falls back cleanly to plain `vector_exact` + `qfilter_v2`, and the `min_vector_similarity` refusal gate always uses the **unboosted** raw similarity score.

### PDF Health Audit (`results/page_health.json`)

Across `84` PDFs / `12,013` pages: `0/84` failed, `93` low-text pages (`< 50` chars: `65` empty + `28` short), `3` PDFs had `213` hidden chars removed on parse (`0` remaining in Neon after Step 1 cleanup), and `0` prompt-injection rule matches.

## Cited Answers & Model Comparison

- Tool-free Gemini REST client (`src/filing_rag/answers.py`): `x-goog-api-key` header only, redirects disabled, pre-LLM weak-evidence gate (`min_vector_similarity=0.50`), strict JSON schema, quote verification (`exact_substring` or `token_overlap >= 0.85`), zero verified citations forces refusal.
- Default model order (`GEMINI_MODEL_ORDER`): **`gemini-3.1-flash-lite` → `gemini-4-hydrogen`** (`gemini-helium` removed).
- **Earlier small-sample, own-filing, automatically scored comparison** (`18` stratified `tune` questions, `11/18` all gold pages present; [`results/model_comparison.md`](results/model_comparison.md)): `flash-lite` `18/18` ok (`8/18` auto-correct, `1,967 ms` mean), `hydrogen` `10/18` ok (`6/18`, `59,572 ms`), `helium` `10/18` ok (`4/18`, `45,957 ms`).
- **Blind human-graded 3-model comparison** (`18` `tune` questions, `qfilter_v2` top-5, `9/18` all gold pages present; [`results/item4_model_compare_summary.md`](results/item4_model_compare_summary.md), [`results/item4_blind_grades_summary.md`](results/item4_blind_grades_summary.md)):

| Model | Succeeded / Errors | Human Correct / Wrong / Unsure | Refusals | Correct Refusals | Correct Missing `>=1` Gold Page | Correct Answered w/ All Gold Pages | Mean / Median Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`gemini-3.1-flash-lite`** (default) | **`18/18` / `0`** | **`11` / `3` / `4`** | `5` | `1` (`00822`) | `3` (`00206`, `00822`, `00995`) | `8` | **`1,472.9 / 1,353.4 ms`** |
| `gemini-helium` | `13/18` / `5` | `9` / `6` / `3` | `4` | `1` | `2` | `7` | `60,102.0 / 61,323.7 ms` |
| `gemini-4-hydrogen` | `17/18` / `1` | `10` / `3` / `5` | `8` | `1` | `2` | `8` | `23,103.6 / 9,405.5 ms` |

- **Unanswerable refusal evaluations (`gemini-3.1-flash-lite`; skipped for `helium` and `hydrogen`):**
  - Without HyDE — easy synthetic (`10` q, [`results/refusal_eval.json`](results/refusal_eval.json)): `1` `similarity_threshold`, `9` `model`, `0` `citation_check`, `0` `not_refused`.
  - Without HyDE — harder covered-company metrics (`10` q, [`results/hard_refusal_eval.json`](results/hard_refusal_eval.json)): `0` `similarity_threshold`, `10` `model`, `0` `citation_check`, `0` `not_refused`.
  - **With current HyDE pipeline (`3g+3d`, `qfilter_v2`, `allow_fallback=False`, `40` calls total: `20` HyDE + `20` answer):**
    - Easy synthetic (`10` q, [`results/refusal_eval_hyde.json`](results/refusal_eval_hyde.json)): `0` `similarity_threshold` (`top_raw_similarity` `0.6501–0.8627`), **`10` `model`**, `0` `citation_check`, `0` `not_refused`, `0` `error`.
    - Harder covered-company metrics (`10` q, [`results/hard_refusal_eval_hyde.json`](results/hard_refusal_eval_hyde.json)): `0` `similarity_threshold` (`top_raw_similarity` `0.7363–0.8232`), **`10` `model`**, `0` `citation_check`, `0` `not_refused`, `0` `error`.

## SEC XBRL Number Verification

- Implemented in [`src/filing_rag/xbrl.py`](src/filing_rag/xbrl.py) and CLI `verify-xbrl`; wired into `answer` (opt-out `--no-xbrl`). Uses `www.sec.gov` and `data.sec.gov` only, with `SEC_USER_AGENT` from `.env`, redirects disabled, `<= 2 req/s` rate limit, and local cache in gitignored `data/sec_cache/`.
- Matches strictly on CIK, mapped US-GAAP concept, exact unit key, and exact `start`/`end` dates + period-day bounds (never `fy`/`fp`). Small-value matching uses strict relative tolerance (`1.5%` / `1.0%`), allowing `<= 0.005` rounding only when magnitude `>= 0.50`.
- **Important:** a **`"match"`** means only that the number agrees with SEC XBRL Company Facts for that stated period, unit, and concept — **not** that the whole answer is right.
- Results: [`results/xbrl_live_check.json`](results/xbrl_live_check.json) (`4` match, `1` mismatch, `5` not_checkable); [`results/xbrl_answer_5tune.json`](results/xbrl_answer_5tune.json) (initial 5-q live run); [`results/xbrl_closeout_checks.json`](results/xbrl_closeout_checks.json) (`0`-model-call replay: MGM `financebench_id_00407` `$416,420,000` vs `$42,905,829,000` → **`mismatch`**, `rel_diff=0.9903`; Microsoft FY2023 revenue `$211,915,000,000` → **`match`**, `rel_diff=0.0`).

## EDGAR HTML Filings & Year-to-Year `Item 1A` Risk Comparison

- **`src/filing_rag/edgar.py`** (`edgar-ingest`, `edgar-answer`): untrusted HTML parser drops scripts/styles/iXBRL hidden tags/CSS- or ARIA-hidden nodes/comments, strips hidden chars, flags injection rules by ID only, caps HTML size (`30 MB`) and parse time (`60 s`), records SHA-256 hashes, and enforces quote verification against cited sections. All `9` ingested filings parse cleanly (`10-K`s: `24` sections each, including `p2_item_6_reserved`; `10-Q`s: `10–11` sections each; `0` flagged).
- **`src/filing_rag/risk_diff.py`** + CLI **`risk-diff`** (`--run-llm` off by default, gated by `--max-calls 50`): order-invariant local matching against the whole other `Item 1A`, running page-header stripping and mid-sentence continuation joins, `<other_year_context>` closest/neighbor passages, passage-local quote verification, whole-other-`Item 1A` absence guard (similarity downgrade kept), tag escaping, and API safety-block handling (`refused`).
- **v1 (`85` calls, [`results/risk_diff_summary.md`](results/risk_diff_summary.md)):** `88` attempts (`3` retries), `0` failed/refused/flagged; `16` `unclear` downgrades; manual 20-item sample graded `8` correct, `10` wrong, `2` unsure.
- **v2 (`64` calls on `gemini-3.1-flash-lite`, no fallback, similarity downgrade kept, max `14 req/60 s`; [`results/risk_diff_v2_summary.md`](results/risk_diff_v2_summary.md)):** `64` attempts (`0` retries), `0` failed, `0` refused, `0` flagged, mean `1,275.7 ms` / median `1,259.38 ms`.

| Company | Candidates | `added` | `removed` | `materially_changed` | `unchanged` | `unclear` (model / unverified) | `refused` | `failed` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MSFT` | `29` | `2` | `0` | `18` | `7` | `2` (`0` / `2`) | `0` | `0` |
| `AMD` | `31` | `5` | `3` | `14` | `8` | `1` (`0` / `1`) | `0` | `0` |
| `NKE` | `4` | `0` | `0` | `1` | `3` | `0` (`0` / `0`) | `0` | `0` |
| **Total** | **`64`** | **`7`** | **`3`** | **`33`** | **`18`** | **`3`** (`0` / `3`) | **`0`** | **`0`** |

- A fresh `20`-item stratified sample (`seed=42`, excluding all old `20` items by passage text including shifted `120`-char overlap) is staged in gitignored `data/risk_review_items_v2.json` and offline `data/risk_grading_20_v2.html`. Manual grading counts are recorded in [`results/risk_grades_20_v2_summary.md`](results/risk_grades_20_v2_summary.md) (`11` correct, `7` wrong, `2` unsure raw; both verifier-downgraded items, `MSFT:14` and `AMD:23`, were graded `wrong`).
- **Status:** risk comparison is experimental; after the verifier, 11 of 16 decided items in a 20-item sample were correct (2 unsure, 2 downgraded).

## Security Controls & CI

- **OWASP LLM Top 10 (2026) & SQLi:** zero Gemini tools/agency; case-insensitive delimiter escaping (`<filing_page>`, `<filing_section>`, `<prev_risk>`, `<curr_risk>`, `<other_year_context>`) and XML attribute escaping; hidden-char stripping & heuristic injection rule logging (rule IDs only); untrusted HyDE output sanitized (`1,500`-char cap, hidden-char stripping, rule-ID flags, embedding-only); strict JSON/type/length/bounds validation (`top_k in [1, 50]`, `ticker`, `form`, `max_chars`, `max_model_tokens` (`512`), `2 MB` API response cap, `MAX_DB_BYTES` (`700 MB`), `risk-diff --max-calls 50`); parameterized `psycopg` v3 SQL exclusively; read-only `DATABASE_READONLY_URL` role (`filing_rag_ro`); HTTPS host allowlists with redirects disabled; API keys in headers only and redacted from errors.
- **Supply chain & CI:** SHA-256 hash-locked `requirements-ci.lock`, `requirements-torch-cpu.lock`, `requirements.lock`; pinned 40-char HF model SHAs with `use_safetensors=True`, `trust_remote_code=False`; `.github/workflows/ci.yml` uses `permissions: contents: read`, `persist-credentials: false`, and SHA-pinned actions.
- **Local checks (`2026-12-31`):** `ruff check .`, `ruff format --check .`, `pytest` (`37 passed`), `bandit -r src -q`, `pip-audit`, dataset/secret leak check, and full-history `gitleaks`. Checked 2026 CVEs: `sentence-transformers==6.3.0` is not affected by CVE-2026-68770 (`os.path.exists` absent in `import_module_class`); `cryptography==51.0.1`, `pypdf==7.4.2`, `psycopg==3.3.11`.

## Known Limitations

1. **Test split reuse:** the `100`-question `test` split has now been evaluated three times (`eval_test_baseline.json`, `eval_test_qfilter_v2.json`, and `eval_test_3g_3d.json`).
2. **Risk comparison is experimental:** after the verifier, 11 of 16 decided items in the fresh 20-item v2 sample were correct (2 unsure, 2 downgraded; `5` remained wrong).
3. **Small-sample model comparison:** the blind human-graded comparison covered `18` `tune` questions; `gemini-helium` and `gemini-4-hydrogen` were not evaluated on the unanswerable refusal suites.
4. **HyDE dependency, cost, and similarity gate:** `answer` makes one extra `gemini-3.1-flash-lite` call per query for HyDE (`~1.3 s` mean on `test`), falling back to plain `vector_exact` + `qfilter_v2` on failure. Because SEC-style HyDE text lifts similarity even for off-topic queries (`0.6501–0.8627` on the easy unanswerable suite), the `0.50` pre-LLM gate caught `0/20` unanswerable questions with HyDE on; refusal relied on the model (`20/20` refused) and citation checks.
5. **Verification scope:** quote matching checks exact substring or token overlap, not semantic entailment; XBRL `"match"` confirms only that single figure/period/unit; `hard_refusal_eval.json` retains `all_absence_checks_zero: false` for raw substring hits (documented with word-boundary checks in [`PROJECT_LOG.md`](PROJECT_LOG.md)).
6. **Retrieval / eval gaps:** `doc@k`/`page@k` are `—` on the frozen unfiltered `test` baseline; end-to-end LLM answer generation has not been evaluated on the `100` `test` questions; keyword/BM25 baselines do not index document titles/years; `eval_test_3g_3d.json` logged `fallback_reasons: {"unknown": 12}` due to reading key `reason` instead of `fallback_reason`.
7. **Prompt-injection & HTML parsing:** heuristic regexes cannot guarantee detection of novel indirect prompt injection (structural safety relies on zero LLM tools).
8. **Dataset licence:** FinanceBench is `cc-by-nc-4.0` (noncommercial use only).

See [`PROJECT_LOG.md`](PROJECT_LOG.md) for detailed history and decisions.
