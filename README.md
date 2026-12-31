# filing-rag

Hybrid RAG retrieval, cited answering, SEC XBRL number verification, and `Item 1A` risk-factor comparison over SEC `10-K` / `10-Q` filings using local `BAAI/bge-small-en-v1.5` embeddings (`384`-dim, pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `safetensors`, `trust_remote_code=False`) and Neon Postgres (`pgvector` exact cosine scan + `tsvector` GIN).

## Dataset Licence & Privacy

- Uses the open sample of **FinanceBench** (`150` questions, `84` referenced PDFs, `157.86 MB`).
- **Licence:** Hugging Face dataset card (`PatronusAI/financebench`) specifies **`cc-by-nc-4.0`** (noncommercial use only).
- **No dataset text or secrets committed:** `data/`, PDFs, JSONL files, backups, `threat-model/`, `.env`, question text, evidence text, and model answers are excluded via `.gitignore`.
- **Tracked `results/`:** contains IDs, document names, 1-based page numbers (or section IDs), counts, rule IDs, and aggregate scores only.
- **Citation rules:** PDF filings (`documents` / `chunks`) cite **1-based PDF page numbers** (`evidence_page_num + 1`, verified `189/189` exact alignment). HTML/iXBRL SEC EDGAR filings (`edgar_documents` / `edgar_chunks`) cite **sections** (`section_id`, `section_heading`, `anchor_id`, `block_index`, `char_start`–`char_end`, verbatim quote) — **never invented page numbers**.

## Storage (Neon Free Tier: `1 GB` / project, `700 MB` stop guard)

- **PDF benchmark corpus (`documents` / `chunks`):** `84` documents, `12,013` pages, `26,086` chunks (`max_observed_chunk_tokens = 452 <= 512`, zero truncation). All `31` stored chunks that originally contained hidden characters (`226` `U+200E` / `U+009F` occurrences across `CORNING_2020_10K`, `CORNING_2021_10K`, `JPMORGAN_2022_10K`) were backed up locally and re-sanitized/re-embedded (`0` remaining).
- **Isolated EDGAR HTML corpus (`edgar_documents` / `edgar_chunks`):** `9` filings (`MSFT`, `AMD`, `NKE`: latest `10-K`, latest `10-Q`, previous-year `10-K`), `1,668` chunks (`1,012` across the `6` latest filings in [`results/edgar_ingest_report.json`](results/edgar_ingest_report.json); `656` across the `3` previous-year `10-K`s in [`results/edgar_prev_10k_report.json`](results/edgar_prev_10k_report.json)).
- **Current Neon DB size:** **`160.08 MB`** (`22.9%` of the `700 MB` stop guard).
- **Indexes:** `chunks_pkey`, `chunks_doc_name_page_num_chunk_index_key`, `chunks_tsv_gin_idx`, `edgar_chunks_pkey`, `edgar_chunks_doc_name_section_id_chunk_index_key`, `edgar_chunks_tsv_gin_idx` (no HNSW/IVFFlat index).

## Retrieval Results

Company-grouped split (`seed=42`): **`50` tuning (`9` companies)** and **`100` final test (`23` companies)**, zero company overlap. Full tables and per-question rank files live in [`results/table.md`](results/table.md).

### Step 1 Unfiltered & Own-Filing Baselines

| Split & Scope | `keyword_or` (`recall@5` / `MRR@10`) | `vector_exact` (`recall@5` / `MRR@10`) | `hybrid_rrf_k60` (`recall@5` / `MRR@10`) | Notes |
| --- | --- | --- | --- | --- |
| `tune` — `all` (`50` q) | `0.1000` / `0.0657` (`doc@5=25/50`, `page@5=5/50`) | **`0.3000` / `0.2247`** (`doc@5=38/50`, `page@5=16/50`) | `0.1800` / `0.1202` (`doc@5=32/50`, `page@5=9/50`) | `0` errors |
| `tune` — `own_filing` (`50` q) | `0.3700` / `0.2462` (`page@5=19/50`) | **`0.5400` / `0.4194`** (`page@5=28/50`) | `0.4500` / `0.3506` (`page@5=24/50`) | `0` errors |
| `test` — `all` (`100` q, frozen) | `0.1400` / `0.1277` (`doc@k`/`page@k`: `—`) | **`0.3100` / `0.2583`** (`doc@k`/`page@k`: `—`) | `0.2200` / `0.1701` (`doc@k`/`page@k`: `—`) | Frozen baseline |

### Shared v2 Question-Only Filter (`qfilter_v2`, frozen at `c8c0d4b` before `test`)

All three retrievers used `infer_target_docs_from_question()` (`src/filing_rag/ablations.py`, question text only; falls back to all `84` filings on no match, ambiguous multi-company match, or unindexed year). Configuration and SHA-256 hashes were frozen in [`results/frozen_qfilter_v2_config.json`](results/frozen_qfilter_v2_config.json) before running the `100` `test` questions once ([`results/eval_tune_qfilter_v2.json`](results/eval_tune_qfilter_v2.json), [`results/eval_test_qfilter_v2.json`](results/eval_test_qfilter_v2.json)). No tuning was performed afterwards.

| Split & Filter Stats | Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean / p95 Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tune` (`50` q; `47` matched, `3` fallback, `gold_in_filter=50/50`) | `keyword_or` | `0.2800` | `0.1838` | `46/50` | `14/50` | `48/50` | `21/50` | `73.37 / 121.14 ms` | `0` |
| `tune` (`mean 1.72` docs when matched) | `vector_exact` | **`0.4200`** | **`0.3417`** | `48/50` | `22/50` | `49/50` | `30/50` | `63.48 / 137.14 ms` | `0` |
| `tune` | `hybrid_rrf_k60` | `0.3400` | `0.2452` | `45/50` | `18/50` | `49/50` | `28/50` | `143.11 / 231.52 ms` | `0` |
| `test` (`100` q; `88` matched, `12` fallback, `gold_in_filter=100/100`) | `keyword_or` | `0.2900` | `0.2246` | `90/100` | `32/100` | `92/100` | `42/100` | `86.44 / 239.98 ms` | `0` |
| `test` (`mean 1.35` docs when matched) | `vector_exact` | **`0.3950`** | **`0.3463`** | `94/100` | `44/100` | `98/100` | `56/100` | `63.86 / 135.39 ms` | `0` |
| `test` | `hybrid_rrf_k60` | `0.3850` | `0.3216` | `95/100` | `45/100` | `96/100` | `59/100` | `154.88 / 361.94 ms` | `0` |

### Local Reranker & Ablations (`50` Tuning Questions Only)

Tested separately in [`results/rerank_ablations.md`](results/rerank_ablations.md) (`cross-encoder/ms-marco-MiniLM-L-6-v2`, pinned `233902d25c440f23af6f7d6e94d2946bac0bee0a`, overlapping `<=512`-token windows with zero silent truncation). Because reranking hurt `MRR@10` on `5/6` pools (`0.3417 → 0.2863` on `qfilter`, `0.4194 → 0.3926` on `own_filing`) and inflated p95 latency `20–34×` (`8.1–14.1 s`), **`src/filing_rag/rerank.py` is kept off by default**.

### PDF Health Audit (`results/page_health.json`)

Across `84` PDFs / `12,013` pages: `0/84` failed, `93` low-text pages (`< 50` chars: `65` empty + `28` short), `3` PDFs had `213` hidden chars removed on parse (`0` remaining in Neon after Step 1 cleanup), and `0` prompt-injection rule matches.

## Cited Answers & Model Comparison

- Tool-free Gemini REST client (`src/filing_rag/answers.py`): `x-goog-api-key` header only, redirects disabled, pre-LLM weak-evidence gate (`min_vector_similarity=0.50`), strict JSON schema, quote verification (`exact_substring` or `token_overlap >= 0.85`), zero verified citations forces refusal.
- Default model order (`GEMINI_MODEL_ORDER`): **`gemini-3.1-flash-lite` → `gemini-4-hydrogen`** (`gemini-helium` removed). Retrieval default in `answer` uses `vector_exact` + v2 `qfilter` (`--no-question-filter` opts out).
- **Small-sample, own-filing, automatically scored comparison** (`18` stratified `tune` questions, `11/18` with all gold pages in top-5, fallback disabled; [`results/model_comparison.md`](results/model_comparison.md)):

| Model | Attempted | Succeeded | Auto-Correct | Citations Verified | Refusals | Mean / Median Latency | Errors (`429`/`503`/Timeout/Other) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-helium` (removed) | `18` | `10` | `4/18` (`22.2%`) | `8/8` | `2` | `45,957 / 45,206 ms` | `0` / `4` / `3` / `1` |
| `gemini-4-hydrogen` (fallback) | `18` | `10` | `6/18` (`33.3%`) | `7/7` | `3` | `59,572 / 75,716 ms` | `0` / `3` / `5` / `0` |
| `gemini-3.1-flash-lite` (default) | `18` | **`18`** | **`8/18` (`44.4%`)** | **`15/15`** | `3` | **`1,967 / 1,704 ms`** | `0` / `0` / `0` / `0` |

- **Unanswerable refusal evaluations (`gemini-3.1-flash-lite`):**
  - Easy synthetic (`10` q, [`results/refusal_eval.json`](results/refusal_eval.json)): `1` `similarity_threshold`, `9` `model`, `0` `citation_check`, `0` `not_refused`.
  - Harder covered-company unreported metrics (`10` q, [`results/hard_refusal_eval.json`](results/hard_refusal_eval.json)): `0` `similarity_threshold`, `10` `model`, `0` `citation_check`, `0` `not_refused`.

## SEC XBRL Number Verification

- Implemented in [`src/filing_rag/xbrl.py`](src/filing_rag/xbrl.py) and CLI `verify-xbrl`; wired into `answer` (opt-out `--no-xbrl`). Uses `www.sec.gov` and `data.sec.gov` only, with `SEC_USER_AGENT` from `.env`, redirects disabled, `<= 2 req/s` rate limit, and local cache in gitignored `data/sec_cache/`.
- Matches strictly on CIK, mapped US-GAAP concept, exact unit key, and exact `start`/`end` dates + period-day bounds (never `fy`/`fp`). Small-value matching uses strict relative tolerance (`1.5%` / `1.0%`), allowing `<= 0.005` rounding only when magnitude `>= 0.50`.
- **Important:** a **`"match"`** means only that the number agrees with SEC XBRL Company Facts for that stated period, unit, and concept — **not** that the whole answer is right.
- Results: [`results/xbrl_live_check.json`](results/xbrl_live_check.json) (`4` match, `1` mismatch, `5` not_checkable); [`results/xbrl_answer_5tune.json`](results/xbrl_answer_5tune.json) (initial 5-q live run); [`results/xbrl_closeout_checks.json`](results/xbrl_closeout_checks.json) (`0`-model-call replay: MGM `financebench_id_00407` `$416,420,000` vs `$42,905,829,000` → **`mismatch`**, `rel_diff=0.9903`; Microsoft FY2023 revenue `$211,915,000,000` → **`match`**, `rel_diff=0.0`).

## EDGAR HTML Filings & Year-to-Year `Item 1A` Risk Comparison

- **`src/filing_rag/edgar.py`** (`edgar-ingest`, `edgar-answer`): untrusted HTML parser drops scripts/styles/iXBRL hidden tags/CSS- or ARIA-hidden nodes/comments, strips hidden chars, flags injection rules by ID only, caps HTML size (`30 MB`) and parse time (`60 s`), records SHA-256 hashes, and enforces quote verification against cited sections. All `9` ingested filings parse cleanly (`10-K`s: `24` sections each, including `p2_item_6_reserved`; `10-Q`s: `10–11` sections each; `0` flagged).
- **`src/filing_rag/risk_diff.py`** + CLI **`risk-diff`** (`--run-llm` off by default, gated by `--max-calls 50`): order-invariant local matching against the whole other `Item 1A`, passage-local quote verification, whole-other-`Item 1A` absence guard for `added`/`removed`, tag escaping, and API safety-block handling (`refused`).
- **Measured `85`-call batch (`gemini-3.1-flash-lite` only, no fallback, max `14 req/60 s`, max `2` retries; [`results/risk_diff_summary.md`](results/risk_diff_summary.md)):** `88` attempts, `3` retries, `0` failed, `0` refused, `0` flagged, mean `2,734.31 ms` / median `1,666.85 ms`.

| Company | Candidates | `added` | `removed` | `materially_changed` | `unchanged` | `unclear` (model / unverified) | `refused` | `failed` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MSFT` | `34` | `6` | `2` | `20` | `0` | `6` (`0` / `6`) | `0` | `0` |
| `AMD` | `33` | `8` | `9` | `13` | `0` | `3` (`0` / `3`) | `0` | `0` |
| `NKE` | `18` | `0` | `1` | `9` | `1` | `7` (`0` / `7`) | `0` | `0` |
| **Total** | **`85`** | **`14`** | **`12`** | **`42`** | **`1`** | **`16`** (`0` / `16`) | **`0`** | **`0`** |

- `15` of the `16` downgrades were quotes claimed as `added` or `removed` that already existed in the other year's `Item 1A` (including `1.00` verbatim matches); `1` lacked verified quotes on both sides. A `20`-item stratified sample (`seed=42`) with side-by-side passages is staged in gitignored `data/risk_review_items.json` and offline `data/risk_grading_20.html` (verdicts hidden until export).

## Security Controls & CI

- **OWASP LLM Top 10 (2026) & SQLi:** zero Gemini tools/agency; case-insensitive delimiter escaping (`<filing_page>`, `<filing_section>`, `<prev_risk>`, `<curr_risk>`) and XML attribute escaping; hidden-char stripping & heuristic injection rule logging (rule IDs only); strict JSON/type/length/bounds validation (`top_k in [1, 50]`, `ticker`, `form`, `max_chars`, `max_model_tokens` (`512`), `2 MB` API response cap, `MAX_DB_BYTES` (`700 MB`), `risk-diff --max-calls 50`); parameterized `psycopg` v3 SQL exclusively; HTTPS host allowlists with redirects disabled; API keys in headers only and redacted from errors.
- **Supply chain & CI:** SHA-256 hash-locked `requirements-ci.lock`, `requirements-torch-cpu.lock`, `requirements.lock`; pinned 40-char HF model SHAs with `use_safetensors=True`, `trust_remote_code=False`; `.github/workflows/ci.yml` uses `permissions: contents: read`, `persist-credentials: false`, and SHA-pinned actions.
- **Local scans passed (`2026-12-31`):** `ruff check .`, `ruff format --check .`, `pytest` (`32 passed`, `pgvector` blocked), `bandit -r src -q` (`exit=0`), `pip-audit` (live packages, `No known vulnerabilities found`), dataset/secret leak check (`59 files, failures=0`), and `gitleaks` (`25 commits, no leaks found`). Checked 2026 CVEs: `sentence-transformers==6.3.0` is not affected by CVE-2026-68770 (`os.path.exists` absent in `import_module_class`); `cryptography==51.0.1`, `pypdf==7.4.2`, `psycopg==3.3.11`.

## Known Limitations

1. **Manual grading pending:** neither the `18`-question answer file (`data/hand_grade_18_flash_lite.json`) nor the `20`-item risk-diff file (`data/risk_grading_20.html`) has been graded by hand yet.
2. **Small-sample model comparison:** the three-model comparison covered `18` `own_filing` `tune` questions with automated scoring only; `gemini-helium` and `gemini-4-hydrogen` were not evaluated on the unanswerable refusal suites.
3. **Database role privilege:** the Neon `.env` role (`neondb_owner`) has `rolcreatedb`, `rolcreaterole`, and `rolbypassrls` enabled; a separate `SELECT`-only Postgres role is recommended for read-only retrieval/answering commands.
4. **Verification scope:** quote matching checks exact substring or token overlap, not semantic entailment; XBRL `"match"` confirms only that single figure/period/unit; `hard_refusal_eval.json` retains `all_absence_checks_zero: false` for raw substring hits (documented with word-boundary checks in [`PROJECT_LOG.md`](PROJECT_LOG.md)).
5. **Retrieval / eval gaps:** `doc@k`/`page@k` are `—` on the frozen unfiltered `test` baseline; end-to-end LLM answer generation has not been evaluated on the `100` `test` questions; keyword/BM25 baselines do not yet index document titles/years.
6. **Prompt-injection & HTML parsing:** heuristic regexes cannot guarantee detection of novel indirect prompt injection (structural safety relies on zero LLM tools); `risk_diff.py` still saw `15/85` false `added`/`removed` LLM proposals before the whole-section guard downgraded them.
7. **Dataset licence:** FinanceBench is `cc-by-nc-4.0` (noncommercial use only).

See [`PROJECT_LOG.md`](PROJECT_LOG.md) for detailed history and decisions.
