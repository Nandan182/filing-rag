# Project Log — filing-rag

No secrets, tokens, credentials, question text, or evidence text belong in this file.

## 2026-12-29 — Step 1 Scaffold & Design Decisions

### Verified Facts
- FinanceBench open sample (`patronus-ai/financebench`): `150` questions, `189` evidence items, `84` unique referenced PDFs (`157.86 MB` total; largest `COCACOLA_2021_10K.pdf` at `9.31 MB`).
- Licence: GitHub root has no `LICENSE` (`404`); Hugging Face card (`PatronusAI/financebench`) specifies `cc-by-nc-4.0` (noncommercial use only).
- Page indexing: README specifies `evidence_page_num` is 0-indexed (`min=0`, `max=303`, `6` zeros). Normalized internally to 1-based (`evidence_page_num + 1`).
- Neon free tier: `1 GB`/project with native `pgvector`. Exact vector search (no HNSW index) keeps estimated Neon DB size around `210–250 MB`.

### Decisions (approved by user)
- Embedding model: `BAAI/bge-small-en-v1.5` (384-dim, 512-token limit) instead of MiniLM (256-token truncation). Chunks sized via the model's tokenizer with zero truncation verified.
- Keyword baseline: safely parameterized OR `tsquery` (not `websearch_to_tsquery` which ANDs terms), ranked via `ts_rank(..., 32)`.
- Vector search: exact cosine `<=>` scan (no HNSW index).
- Split: company-grouped `~50` tune / `~100` test (`seed=42`), no company overlap; all documents remain searchable for every query.
- PDF parser: `pypdf` (BSD-3-Clause, pure Python).
- Pause before Neon Postgres ingestion until `DATABASE_URL` is added to `.env`.
- Do not commit dataset data, PDFs, question text, or evidence text; ask before pushing or creating the GitHub remote.

## 2026-12-29 — Step 1 Pre-Ingestion Pipeline, Download, Checks & Scans

### Done
- Installed CPU-only `torch==2.16.0+cpu`, `pypdf==7.4.2`, `sentence-transformers==6.3.0`, `psycopg[binary]==3.3.11`, `pgvector==0.5.1`, `python-dotenv==1.2.5`, `pytest==9.2.0`; pinned exact versions in `requirements.txt` (`53` pins) and `requirements-dev.txt` (`4` dev pins).
- Upgraded `setuptools` from `78.1.0` to `84.2.1` after `pip-audit` flagged 5 known CVEs (`PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w`). Re-run: `No known vulnerabilities found` (`--no-deps` on all 57 packages, `+cpu` suffix stripped in temp audit copy).
- Implemented Step 1 modules (`config.py`, `dataset.py`, `downloader.py`, `pdf_chunker.py`, `embeddings.py`, `db.py`, `retrievers.py`, `evaluate.py`, `cli.py`) and unit/security tests (`tests/test_filing_rag.py`).
- Fixed `Config.from_env(require_db=False)` so non-DB commands (`download`, `prepare`) do not fail on a placeholder/incomplete `DATABASE_URL` in `.env`.
- Downloaded FinanceBench open sample pinned at commit `cc39aeb4afdf33909ee1412188bf89035950c2eb` into gitignored `data/`: `150` questions, `84` referenced PDFs, `158.75 MB`, SHA-256 manifest verified, `cc-by-nc-4.0`.
- Ran `prepare` with `BAAI/bge-small-en-v1.5` (384-dim, 512-token limit):
  - Before empty-password decrypt: `45/84` PDFs parsed (`6,230` pages, `13,304` chunks, `max_observed_chunk_tokens=452 <= 512`, zero truncation).
  - Page alignment on parsed docs (`102` evidence items): `102` exact 1-based page matches (`0` prev, `0` next, `0` below threshold).
  - Company-grouped split (`seed=42`, IDs only — no question/evidence text): **`50` tune (`9` companies) / `100` test (`23` companies)**, `disjoint_companies: true`.
  - Diagnosed all `39` failed PDFs: `38` open cleanly with empty user password `reader.decrypt("")` (support added to `pdf_chunker.py` with unit test for locked PDFs); `1` (`ADOBE_2022_10K`) requires `cryptography>=3.1` for AES encryption.
- Fixed `FutureWarning` in `embeddings.py` (`get_embedding_dimension` with fallback).

### Paused Before Ingestion
- Awaiting user confirmation that a valid Neon `DATABASE_URL` (`postgresql://...?sslmode=require`) is saved in `.env` (existing `.env` failed hostname validation; value never read/printed).
- Awaiting user decision on adding `cryptography` (BSD-3-Clause/Apache-2.0) to parse `ADOBE_2022_10K` (otherwise `83/84` PDFs parse and `ADOBE_2022_10K` stays reported as failed).
- Awaiting user decision on public vs private repo before creating remote or pushing.

## 2026-12-29 — `cryptography` Added, `84/84` PDFs Verified & `pip-audit` Clean

### Done
- Added `cryptography==51.0.1` (`cffi==2.1.1`, `pycparser==3.12`) to `requirements.txt` (`56` pins total) per user approval.
- Re-ran `pip-audit` (`--no-deps` on all pinned packages, `+cpu` stripped in temp audit copy): **`No known vulnerabilities found`** (`PIPAUDIT_EXIT=0`).
- Re-ran `prepare` with `BAAI/bge-small-en-v1.5`:
  - **`documents_ok: 84/84`** (`documents_partial_or_failed: []`, including `ADOBE_2022_10K`).
  - `extracted_pages: 11,948`, `total_chunks: 26,086`, **`max_observed_chunk_tokens: 452`** (`<= 512`, zero truncation).
  - **`page_alignment_1based`: `189/189` exact page matches** (`0` prev, `0` next, `0` missing, `0` below threshold, `0` empty).
  - Company-grouped split (`seed=42`, IDs only): **`50` tune (`9` companies) / `100` test (`23` companies)**, `disjoint_companies: true`.

## 2026-12-29 — Neon Ingestion & Frozen Step 1 Baseline Evaluation (`c80b9c3`)

### Done
- Fixed `connect_postgres()` (`d97cf78`) to optionally run `CREATE EXTENSION IF NOT EXISTS vector;` before `register_vector(conn)` on a fresh Neon database (`pgvector 0.8.7`).
- Live SQL smoke test on Neon passed (`keyword_or`, stopwords-only, SQLi string, exact vector scan); confirmed indexes: `chunks_pkey`, `chunks_doc_name_page_num_chunk_index_key`, `chunks_tsv_gin_idx` (no HNSW/IVFFlat).
- Initial ingest dropped idle SSL on `[2/84]` during CPU embedding (Neon scales idle sockets to zero after 5 min) and left a 0-chunk doc row.
- Fixed in `c80b9c3`: atomic `upsert_document_and_chunks()` in one transaction, short-lived reconnect-safe connections with 1 retry, resumable skipping of `status='ok'` docs with `> 0` chunks, and 2 persistent CPU worker processes (`4` threads each).
- Completed full ingestion into Neon Postgres (`1h52m51s`): **`84/84` documents (`status=ok`)**, **`26,086` chunks**, **`146.41 MB`**, `failed_or_partial_docs: []`.
- Ran **`tune` split** (`50` questions, `9` companies, all `84` docs searchable, `0` errors):
  - `keyword_or`: `recall@5=0.1000`, `MRR@10=0.0657`, `364.15 ms/q` (`doc@5=25/50`, `page@5=5/50`, `doc@10=26/50`, `page@10=9/50`).
  - `vector_exact`: `recall@5=0.3000`, `MRR@10=0.2247`, `316.86 ms/q` (`doc@5=38/50`, `page@5=16/50`, `doc@10=44/50`, `page@10=22/50`).
  - `hybrid_rrf_k60`: `recall@5=0.1800`, `MRR@10=0.1202`, `676.72 ms/q` (`doc@5=32/50`, `page@5=9/50`, `doc@10=41/50`, `page@10=17/50`).
- Ran **frozen `test` baseline** (`100` questions, `23` companies, all `84` docs searchable, `0` errors, settings untouched from `c80b9c3`):
  - `keyword_or`: `recall@5=0.1400`, `MRR@10=0.1277`, `392.10 ms/q`.
  - `vector_exact`: `recall@5=0.3100`, `MRR@10=0.2583`, `299.80 ms/q`.
  - `hybrid_rrf_k60`: `recall@5=0.2200`, `MRR@10=0.1701`, `733.15 ms/q`.

### Diagnosis / Pending
- `keyword_or` (`ts_rank(..., 32)` without IDF weighting or `doc_name` indexing) dragged down `hybrid_rrf_k60` vs `vector_exact`. Candidate Step 2 improvements (not yet done): BM25/IDF lexical retrieval, indexing `doc_name` (company/period), reranking, and LLM answer generation.
- Awaiting confirmation before creating and pushing `Nandan182/filing-rag` publicly.

## 2026-12-30 — Step 1 Gap Fixes, CI, Lockfiles, Own-Filing Tune Eval & Audits

### Done
- Pinned `BAAI/bge-small-en-v1.5` to exact cached snapshot commit `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (contains `model.safetensors`, verified offline load) with explicit `trust_remote_code=False` and `model_kwargs={"use_safetensors": True}` (`767223f`).
- Added `src/filing_rag/text_safety.py`: strips hidden/control/bidi Unicode characters (preserving tab/LF/CR) and flags heuristic prompt-injection patterns by rule ID only (zero raw text logged).
- Updated `pdf_chunker.py`: enforced `MAX_PARSE_SECONDS = 60.0` (injectable clock), tracked `empty_pages`, `low_text_pages` (`< 50` chars), `hidden_chars_removed`, and `flagged_pages`, and added read-only `audit-pdfs` CLI command + `build_page_health_report()`.
- Updated `retrievers.py`, `embeddings.py`, `evaluate.py`, and `cli.py`:
  - Applied `validate_query_text()` (length, NUL rejection, hidden-char stripping) in `embed_query()`.
  - Added static parameterized own-filing SQL queries (`KEYWORD_OR_DOC_SQL`, `EXACT_VECTOR_DOC_SQL`) and `--scope {all,own_filing,both}`.
  - Computed `doc@5`, `page@5`, `doc@10`, `page@10` in code, exported per-question ranks (IDs, page numbers, and scores only), and generated `results/table.md`.
- Added `ruff==0.17.8` config in `pyproject.toml` and `requirements-dev.txt`, generated SHA-256 hash-locked `requirements-ci.lock` (9 packages), `requirements-torch-cpu.lock` (29 hashes), and `requirements.lock` (60 packages), and added SHA-pinned read-only GitHub Actions workflow `.github/workflows/ci.yml` (`14daebe`).
- Untracked ignore rule removed for `results/` so only IDs, page numbers, counts, rule IDs, and aggregate scores are tracked.
- Read-only Neon audit (no DB rows changed, nothing rebuilt/re-embedded): **`31` of `26,086` stored chunks** across **`3` docs** would change under hidden-char stripping (`CORNING_2020_10K`: `26`, `CORNING_2021_10K`: `4`, `JPMORGAN_2022_10K`: `1`; `224` `U+200E` and `2` `U+009F` occurrences; `0` injection matches).
- Read-only `audit-pdfs` across all `84` PDFs (`12,013` total pages → `results/page_health.json`): `65` empty (`0`-char) pages, `93` low-text pages (`< 50` chars, incl. empty), `3` docs with `213` hidden chars removed (diff vs `226` in DB due to chunk overlap), `0` injection-flagged pages.
- Ran `eval --split tune --scope both` (`50` tuning questions only; frozen `100` test questions NOT re-run; `results/eval_test_baseline.json` copied verbatim from `data/eval_test_baseline.json`):
  - `tune` / `all`: `keyword_or` `0.1000` / `0.0657` (`doc@5=25/50`, `page@5=5/50`), `vector_exact` `0.3000` / `0.2247` (`doc@5=38/50`, `page@5=16/50`), `hybrid_rrf_k60` `0.1800` / `0.1202` (`doc@5=32/50`, `page@5=9/50`).
  - `tune` / `own_filing`: `keyword_or` `0.3700` / `0.2462` (`page@5=19/50`), `vector_exact` `0.5400` / `0.4194` (`page@5=28/50`), `hybrid_rrf_k60` `0.4500` / `0.3506` (`page@5=24/50`).
  - `0` flagged tuning queries, `0` errors.
- Added unit/security tests covering model revision pinning, `use_safetensors=True`, `trust_remote_code=False`, BGE query prefix, hidden-char stripping, injection flagging (with zero-width evasion), page-count/parse-time limits, low-text reporting, own-filing parameterized SQL, recall edge cases, `doc@k`/`page@k`, per-question rank sanitization, and Markdown table rendering (`16` tests passing).

### Decisions / Pending
- Stored Neon chunks (`31` affected by `U+200E` / `U+009F`) left untouched pending user decision on whether to re-sanitize/re-embed those `3` documents.
- `test` split left frozen (no re-run); `doc@k`/`page@k` shown as `—` in `results/table.md` and `README.md`.

## 2026-12-30 — Feature 1 Code (Cited Answers, Verification, Refusal, Fallback)

### Verified Pre-Checks
- Confirmed `90abc72` pushed to `origin/main` (`Nandan182/filing-rag`) and CI run `52703956350` passed.
- Verified Neon free-tier limits (`1 GB`/project storage, `100 CU-hours`/month, `5 GB` egress, auto-suspend `5 min`); actual DB size is `146.41 MB` (`84` docs, `26,086` chunks). Lowered `MAX_DB_BYTES` stop guard in `config.py` to `700_000_000` (`700 MB`).
- Verified exact model names from `pr-review-agent/src/pr_review_agent/config.py` (read-only) and confirmed all three are available on `GEMINI_API_KEY` via read-only `v1beta/models`: `gemini-helium`, `gemini-4-hydrogen`, `gemini-3.1-flash-lite`.
- Free-tier quotas found in public guides/docs (verify live per project in AI Studio Rate Limits):
  - `gemini-helium`: `5 RPM`, `20 RPD`, `250,000 TPM`.
  - `gemini-4-hydrogen`: `5 RPM`, `20 RPD`, `250,000 TPM`.
  - `gemini-3.1-flash-lite`: `15 RPM`, `500 RPD`, `250,000 TPM`.
- All `50` tuning questions have top vector similarity `>= 0.579` (`all`: `min=0.611`, `median=0.738`, `max=0.857`; `own_filing`: `min=0.579`, `median=0.723`, `max=0.857`).

### Done
- Added `src/filing_rag/answers.py` (zero new dependencies; stdlib `urllib.request`, redirects disabled, `x-goog-api-key` header, tool-free JSON schema output):
  - Prompt isolates `<filing_page>` text as untrusted data, strips hidden chars, escapes closing tags, and flags injection patterns by rule ID only.
  - Pre-LLM weak-evidence refusal gate (`min_vector_similarity`, default `0.50`).
  - Strict JSON schema validation and citation verification (`exact_substring`, `token_overlap >= 0.85`, `page_not_provided`, `unverified_quote`); downgrades non-refusal responses with zero verified citations to refusal.
  - Configurable model order and fallback chain (`GEMINI_MODEL_ORDER` or `GEMINI_MODEL` / `GEMINI_FALLBACK_MODEL` / `GEMINI_LAST_RESORT_MODEL`), logging every `FallbackEvent` and `model_used`; supports `allow_fallback=False` for isolated model evaluation.
  - Deterministic `score_answer_correctness()` (numeric w/ scale tolerance, leading yes/no, token F1).
- Updated `config.py`, `dataset.py` (in-memory `answer` field only, never logged/committed), and `cli.py` (`answer` and resumable `compare-models` subcommands; blocks non-`tune` splits).
- Added unit and failure-case tests (`19` total passing, including with `pgvector` blocked).

## 2026-12-30 — Small-Sample 3-Model Comparison & Unanswerable Refusal Eval

### Done
- Selected deterministic `18`-question stratified tune sample (`results/sample_18_tune_ids.json`, `2` per company across all `9` tuning companies, `seed=42`, `own_filing` top-5): **`11/18`** had all gold evidence pages in top-5, **`7/18`** did not.
- Ran **small-sample comparison** (`allow_fallback=False`, identical retrieved pages/prompt, checkpointed after every call in `results/model_compare_ckpt.json`, `0` fallbacks, `0` model mismatches):
  - `gemini-helium` (`18` attempted): `10` ok, **`8` err** (`4` HTTP `503`, `3` timeouts, `1` `AnswerValidationError`), `4/18` correct (`22.2%`), `8/8` citations verified, `2` model refusals (`0` citation-check downgrades), `45,957 ms` mean / `45,206 ms` median. Head-to-head vs `flash-lite` on `10` shared ok: **`4 vs 5`** (`gold_present(6)`: **`4 vs 4`**).
  - `gemini-4-hydrogen` (`18` attempted): `10` ok, **`8` err** (`3` HTTP `503`, `5` timeouts), `6/18` correct (`33.3%`), `7/7` citations verified, `3` model refusals (`0` citation-check downgrades), `59,572 ms` mean / `75,716 ms` median. Head-to-head vs `flash-lite` on `10` shared ok: **`6 vs 4`** (`gold_present(6)`: **`5 vs 3`**).
  - `gemini-3.1-flash-lite` (`18` attempted): **`18` ok, `0` err**, **`8/18` correct (`44.4%`)**, **`15/15` citations verified**, `3` model refusals (`0` citation-check downgrades), **`1,967 ms` mean / `1,704 ms` median**.
- Added `10` original synthetic unanswerable questions (`tests/unanswerable_questions.json`) and evaluated refusal breakdown separately (`results/refusal_eval.json`, `min_vector_similarity=0.50`; `9` passing questions tested on `gemini-3.1-flash-lite` only so `helium`/`hydrogen` stay at `18/20 RPD`):
  - `similarity_threshold`: **`1/10`** (`unans_01`, `0.4651`)
  - `model`: **`9/10`** (`unans_02`–`unans_10`, `1.0–3.3 s`, `0` errors)
  - `citation_check`: **`0/10`**
  - `not_refused`: **`0/10`**
- Note: `gemini-helium` and `gemini-4-hydrogen` were NOT called on the unanswerable suite yet (already at `18/20 RPD`). First unanswerable LLM run hit an idle Neon SSL drop during model load; fixed script to pre-embed before opening short-lived Neon connections and resumed from checkpoint without repeating finished calls.

### Pending Approval
- Awaiting user approval on chosen default model order (`gemini-3.1-flash-lite` recommended primary due to `100%` reliability, `1.7 s` median, `500 RPD` vs `44.4%` error rate / `45–76 s` median / `20 RPD` on `helium` and `hydrogen`; optional alternative `gemini-4-hydrogen` → `gemini-3.1-flash-lite`) before updating `DEFAULT_GEMINI_MODELS` and starting Feature 2 (local reranker).

## 2026-12-30 — Feature 1 Finalized, Hard Unanswerables & Feature 2 Ablations

### Done
- Updated `DEFAULT_GEMINI_MODELS` to `("gemini-3.1-flash-lite", "gemini-4-hydrogen")` (`gemini-helium` removed), updated tests and `README.md` (`bec8cb4`), labeling the comparison explicitly as a small-sample, own-filing, automatically scored comparison.
- Re-ran the `18` stratified tune questions on `gemini-3.1-flash-lite` only into gitignored `data/hand_grade_18_flash_lite.json` (`18/18` ok, `0` err, `3` refused, `8/18` auto-correct) for manual grading.
- Added `10` harder covered-company unanswerable questions (`tests/hard_unanswerable_questions.json`) and verified absence in Neon (`8/10` zero hits on all check terms; `AMD_2022_10K` `\yryzen\s+7000\y` / `\yunit\s+shipment` pages all lacked retail/q4/unit_num; `BLOCK_2020_10K` `\ycac\y` = `0`). Refusal breakdown (`results/hard_refusal_eval.json`): `similarity_threshold=0/10` (`0.665–0.736`), `model=10/10` (`gemini-3.1-flash-lite`, `1.0–1.4 s`), `citation_check=0/10`, `not_refused=0/10`.
- Implemented Feature 2 (zero new Python packages, zero schema changes, zero re-embedding):
  - `src/filing_rag/rerank.py`: `cross-encoder/ms-marco-MiniLM-L-6-v2` pinned to `233902d25c440f23af6f7d6e94d2946bac0bee0a` (`safetensors`, `trust_remote_code=False`) with overlapping token-bounded sliding windows (no silent 512-token truncation; unit-tested with a `> 685`-token chunk whose answer appears only at the end).
  - `src/filing_rag/ablations.py`: in-memory `BM25PageIndex`, `infer_target_docs_from_question()` (question text only), `weighted_reciprocal_rank_fusion()`, `percentile_ms()`, and parameterized `ANY(%(doc_names)s)` SQL helpers.
- Measured all ablations on the `50` tuning questions only (`results/rerank_ablations.json`, `results/rerank_ablations.md`; `100` test questions untouched):
  - Question-only filing filter: matched `49/50`, gold doc inside filter `50/50`, fallback-to-all `1/50`, mean `1.71` docs. `vector_exact_qfilter`: `recall@5=0.4200` (`+0.1200`), `MRR@10=0.3417` (`+0.1170`), `cand_hit@30=38/50` (`0.75`), `p95=404 ms`.
  - `bm25`: `0.1200` / `0.0904` (`all`, `26 ms` p95), `0.3000` / `0.1703` (`own_filing`).
  - `weighted_rrf_2_1_bm25_qfilter`: `recall@5=0.4300`, `MRR@10=0.2979`, `cand_hit@30=40/50` (`0.78`).
  - MS MARCO reranker (`199–233` long chunks split cleanly, `max_pair_tokens_seen=512`): mixed — improved `recall@5` on 5/6 pools (`+0.01` to `+0.10`), **hurt `MRR@10` on 5/6 pools** (`0.2247 → 0.1472` `all`, `0.3417 → 0.2863` `qfilter`, `0.4194 → 0.3926` `own_filing`), and raised p95 latency to `8.1–14.1 s` (`20–34×` slower).

### Decision / Pending
- **Do not enable the MS MARCO reranker by default** (not wired into `answer`). Awaiting user confirmation on whether to remove `src/filing_rag/rerank.py` or keep it as an opt-in ablation module, whether to wire `infer_target_docs_from_question()` into `answer`, and OK to start Feature 3 (SEC XBRL number verification).

## 2026-12-30 — Question Filter Wired, Alias Fixes & Feature 3 (SEC XBRL Verifier)

### Done
- Hardened `infer_target_docs_from_question()` in `src/filing_rag/ablations.py`: removed risky bare aliases (`"block"`, `"square"`, `"ko"`, `"aes"`), switched tickers and `Block's`/`Square's` phrases to case-sensitive matching, and fell back to all filings (`None`) on no match, multiple ambiguous companies, or unindexed requested year.
- Wired the question-only filing filter into `cli.py` `answer` (using `vector_exact`, opt-out `--no-question-filter`) and kept `src/filing_rag/rerank.py` off by default (documented in module docstring and `README.md`).
- Re-measured `vector_exact_qfilter` on the `50` tuning questions (`results/qfilter_v2_tune.json`; `100` test questions untouched): `47/50` matched, `3/50` fallback-to-all (`2` `no_company_match`, `1` `requested_year_not_indexed`), gold doc in filter `50/50`, mean `1.72` docs, `recall@5=0.4200`, `MRR@10=0.3417`, `doc@5=48/50`, `page@5=22/50`, `doc@10=49/50`, `page@10=30/50`, `433.85 ms` mean / `612.56 ms` p95.
- Implemented Feature 3 (`src/filing_rag/xbrl.py` + `verify-xbrl` CLI command; zero new packages, zero schema changes):
  - Free SEC API only (`www.sec.gov`, `data.sec.gov`), HTTPS allowlist, redirects disabled, compliant `SEC_USER_AGENT` from `.env`, `<= 2 req/s` rate limit, cached in gitignored `data/sec_cache/`.
  - Matches strictly on company CIK, explicit US-GAAP concept map, exact unit key, and exact `start`/`end` dates + day-length bounds (never relies on `fy`/`fp`). Explicit outcomes: `match`, `mismatch`, `not_checkable`.
- Added unit and failure-case tests (`23` total passing, including with `pgvector` blocked): risky alias rejections, ambiguous multi-company/unindexed-year fallbacks, `fy`/`fp` comparative-period trap, quarterly vs annual duration, instant w/ stray `start`, unit mismatch, unmapped metric, unknown company, rate limiter, cache reuse, and SEC HTTP error -> `not_checkable`.
- Live SEC XBRL check (`results/xbrl_live_check.json`): `4` `match`, `1` `mismatch`, `5` `not_checkable` (correctly rejected wrong `2022-01-01` start date for AMD's 53-week `2021-12-26`–`2022-12-31` FY2022).

### Pending
- Awaiting approval before Features 4 (newer SEC EDGAR filings) and 5 (year-to-year risk comparison).

## 2026-12-30 — Feature 3 Wired Into `answer` & Feature 4 Design Plan

### Done
- Extended `answers.py` and `cli.py` `answer` to emit and strictly validate `numeric_claims` as untrusted input (bounded count/lengths, finite non-bool numbers, strict ISO `YYYY-MM-DD` dates, hidden-char stripping, accounting parentheses negatives supported).
- Grounding gate (`check_numeric_claims_grounded()`): checks a claim against SEC XBRL **only** when its number appears in both `answer` and a verified cited page; SEC/XBRL exceptions and missing `SEC_USER_AGENT` never break the answer (opt-out `--no-xbrl`).
- Updated `README.md` to state explicitly that `"match"` means the number agrees with XBRL for that stated period, not that the whole answer is right.
- Added failure-case unit tests (`24` passing with `pgvector` blocked).
- Ran `5` deterministic tuning questions live on `gemini-3.1-flash-lite` through `vector_exact_qfilter` → grounded XBRL check (`results/xbrl_answer_5tune.json`, `0` errors):
  - `financebench_id_00206` (`qfilter`, 4 docs): answered (`1/1` cit verified), `0` claims.
  - `financebench_id_00407` (`qfilter`, 1 doc): answered (`1/1` cit verified), `1` claim (`MGM Resorts International`, `total_assets`, `$416.42M`, `in_answer=true`, `on_cited_page=true`) → `not_checkable` (`company_cik_not_found`). Fixed `resolve_cik()` afterward to also match exact normalized SEC legal `title` strings (unit-tested).
  - `financebench_id_00494` (`fallback_all`): answered (`1/1` cit verified), `0` claims.
  - `financebench_id_00563` (`qfilter`, 2 docs): `refused=true` (missing segment revenue data), `0` claims.
  - `financebench_id_00684` (`qfilter`, 3 docs): answered (`2/2` cit verified), `2` claims (`revenue`, `net_income`) → both `on_cited_page=true`, `in_answer=false` → `not_checkable` (`claim_number_not_in_answer`).
- Drafted Feature 4 design only (no code or downloads): Microsoft, AMD, Nike latest `10-K` and `10-Q` (`6` filings), HTML citation options without invented page numbers, DB size estimate (`~4–8 MB` added), and benchmark isolation from the `84`-filing corpus.

### Pending
- Awaiting user approval on Feature 4 design decisions (HTML citation format and corpus isolation approach) before writing any Feature 4 code or downloading filings.

## 2026-12-30 — Feature 3 Close-Out & Feature 4 (EDGAR HTML Filings, Separate Tables)

### Done
- **Feature 3 close-out:**
  - Re-checked MGM claim (`financebench_id_00407`, `$416,420,000`, `total_assets`, `instant` `2023-06-30`) with `0` model calls: SEC XBRL `Assets` (`CIK 0000789570`, `10-Q` filed `2023-08-02`) = **`$42,905,829,000`** → **`mismatch` (`rel_diff = 0.9903`)**. Claimed figure was wrong for consolidated total assets.
  - Tightened `_numbers_match()` in `answers.py` and `verify_claim_against_facts()` in `xbrl.py`: removed loose `0.05` / `0.01` absolute epsilons; enforced strict relative tolerance (`1.5%` / `1.0%`), allowing `<= 0.005` rounding only when magnitude `>= 0.50`. Added failing unit tests for tiny EPS and ratios.
  - Ran full `answer` CLI on Microsoft FY2023 revenue (`1/5` calls used, `gemini-3.1-flash-lite`): `question_filter -> ["MICROSOFT_2023_10K"]`, p.`95` `exact_substring` verified, XBRL **`status: "match"`** (`$211,915,000,000`, `rel_diff = 0.0`, `1.36 s`).
- **Feature 4 (`src/filing_rag/edgar.py`, `edgar-ingest`, `edgar-answer`, zero new packages):**
  - Separate `edgar_documents` and `edgar_chunks` tables (no `page_num` column; cites `section_id`, `section_heading`, `anchor_id`, `block_index`, `char_start`, `char_end`, verbatim `quote`).
  - Untrusted HTML parser ignores scripts/styles/iXBRL `<ix:header>`/`<ix:hidden>`, CSS/ARIA hidden elements, and comments; strips hidden Unicode chars; flags injection-like text by rule ID only; enforces `30 MB` size cap and `60 s` parse-time limit; records SHA-256 hashes; verifies section quotes (zero verified → refusal).
  - Downloaded and ingested latest `10-K`/`10-Q` HTML filings for `MSFT`, `AMD`, `NKE` (`6` docs, `1,087` chunks, `0` flagged sections, `3–5` hidden blocks ignored/filing, DB `146.41 → 153.59 MB`, `+7.18 MB`). Original `documents = 84`, `chunks = 26,086` untouched.
  - Spot-checked headings across all `6` filings (`results/edgar_ingest_report.json`): Nike `10-K` (`23`) and `10-Q` (`11`) clean; AMD `10-K` (`24`) mostly clean (`1` stray `item_6`); AMD `10-Q` (`5`) missed `Part I` Items `1–4`; MSFT `10-K` (`137`, `30` `< 150` chars) and `10-Q` (`75`, `13` `< 150` chars) over-split on non-link TOC rows and running `Item` headers.
  - Updated `README.md` (`PDF filings cite pages; HTML filings cite sections`).
  - Added unit/failure tests (`26` total passing with `pgvector` blocked).

### Pending
- Awaiting user OK on fixing the MSFT/AMD 10-Q HTML heading splitter (before re-ingesting `edgar_chunks`) and starting Feature 5 (year-to-year risk comparison).

## 2026-12-30 — EDGAR Heading Fix, Prev-Year 10-Ks & Feature 5 Local Matching

### Done
- **Heading splitter fix (`src/filing_rag/edgar.py`) & targeted re-ingestion:**
  - Rejected bare non-link TOC rows and repeated running `Item` headers, handled `|` table-cell headings and `[RESERVED]` titles, ignored inline prose sentences, and deduplicated repeated `Signatures`.
  - Re-ingested and re-embedded **only** the `3` filings that parsed badly (`results/edgar_ingest_report.json`):
    - `MSFT_20260630_10K_EDGAR`: `137 → 24` sections, `230` chunks (Cover + Items `1–15` + Signatures, all anchored).
    - `MSFT_20260930_10Q_EDGAR`: `75 → 10` sections, `140` chunks (Cover + P1 Items `1–4` + P2 Items `1, 1A, 2, 5, 6`, all anchored).
    - `AMD_20260926_10Q_EDGAR`: `5 → 10` sections, `138` chunks (Cover + P1 Items `1–4` + P2 Items `1, 1A, 2, 5, 6`).
  - `edgar_documents = 6`, `edgar_chunks = 1,010`, DB `156.66 MB`, `documents = 84` / `chunks = 26,086` untouched. Added `test_edgar_heading_splitter_skips_toc_running_headers_and_catches_table_headings()`.
- **Previous-year `10-K` ingestion (`results/edgar_prev_10k_report.json`):**
  - Downloaded and ingested the 2nd newest `10-K` for all three companies into the separate `edgar_documents`/`edgar_chunks` tables (`24` clean sections each, `0` flagged):
    - `MSFT_20250630_10K_EDGAR` (filed `2025-07-30`): `225` chunks, `p1_item_1a_risk_factors = 68,858` chars, `6` hidden blocks ignored.
    - `AMD_20241228_10K_EDGAR` (filed `2025-02-05`): `215` chunks, `p1_item_1a_risk_factors = 125,989` chars, `3` hidden blocks ignored.
    - `NKE_20250531_10K_EDGAR` (filed `2025-07-17`): `216` chunks, `p1_item_1a_risk_factors = 96,805` chars, `3` hidden blocks ignored.
  - Totals: `edgar_documents = 9`, `edgar_chunks = 1,666`, DB **`157.55 MB`** (`22.5%` of `700 MB` guard). Original `documents = 84` and `chunks = 26,086` untouched.
- **Feature 5 (`src/filing_rag/risk_diff.py`, unit tests, local matching only):**
  - Implemented order-invariant whole-section matching against the entire other `Item 1A`, passage-local quote verification (never whole-doc unigram bag-of-words), whole-other-`Item 1A` absence guard for `added`/`removed` (exact substring, single-passage content-token containment, and 5-gram overlap), `<prev_risk>`/`<curr_risk>` tag escaping, and rule-ID-only injection flagging. Zero `assert` statements in `src/`, zero new packages, zero schema changes.
  - Added `test_risk_diff_matching_whole_section_guards_and_tag_escaping()` (`28` total tests passing with `pgvector` blocked).
  - Ran local matching (`results/risk_diff_local_summary.json`, `0` Gemini calls made):
    - `MSFT`: `81 / 98` passages (`67 / 67` unchanged) → **`34` candidates** (`11` added, `3` removed, `20` materially changed).
    - `AMD`: `141 / 145` passages (`120 / 121` unchanged) → **`33` candidates** (`10` added, `9` removed, `14` materially changed).
    - `NKE`: `121 / 118` passages (`103 / 104` unchanged) → **`18` candidates** (`4` added, `4` removed, `10` materially changed).
    - Total: **`85` candidate calls**.

### Paused Pending Approval
- Stopped before calling `gemini-3.1-flash-lite` because **`85` > `50`**-call limit. Awaiting user approval to run all `85` calls (checkpointed) and write gitignored `data/risk_review_items.json` + metadata-only `results/risk_diff_summary.{json,md}`, or to narrow/adjust thresholds first.

## 2026-12-30 — Feature 5 `85`-Call `gemini-3.1-flash-lite` Batch Complete

### Done
- Fixed stale `chunks_ingested_this_run` in `results/edgar_ingest_report.json` (`1087 → 1010`, matching `edgar_chunks` and the sum of per-filing chunk counts).
- Updated `src/filing_rag/risk_diff.py` (plus unit test) to classify Gemini API safety blocks (`promptFeedback.blockReason` / `finishReason` block values) cleanly as `refused` rather than retrying as `failed`.
- Ran all `85` Item 1A risk comparison calls on **`gemini-3.1-flash-lite`** only (`allow_fallback=False`, `4.5 s` min spacing, max `14` requests in any `60 s` window, max `2` retries, checkpointed after every call; `results/risk_diff_summary.json`, `results/risk_diff_summary.md`):
  - `88` HTTP attempts, `3` retries (all succeeded), **`0` `failed`**, **`0` `refused`**, **`0` flagged candidates**, mean `2,734.31 ms` / median `1,666.85 ms`.
  - Overall final labels: `added = 14`, `removed = 12`, `materially_changed = 42`, `unchanged = 1`, `unclear = 16` (`0` model-returned, **`16` unverified downgrades**: `15` quotes found in whole other `Item 1A`, `1` missing/unverified both quotes), `84` non-`unchanged`.
  - `MSFT` (`34`): `added=6`, `removed=2`, `materially_changed=20`, `unchanged=0`, `unclear=6` (`6` unverified), `refused=0`, `failed=0`.
  - `AMD` (`33`): `added=8`, `removed=9`, `materially_changed=13`, `unchanged=0`, `unclear=3` (`3` unverified), `refused=0`, `failed=0`.
  - `NKE` (`18`): `added=0`, `removed=1`, `materially_changed=9`, `unchanged=1`, `unclear=7` (`7` unverified), `refused=0`, `failed=0`.
- Wrote gitignored `data/risk_review_items.json` (confirmed ignored via `git check-ignore`): all `85` items with side-by-side passages (plus nearest other-filing passage when one side was absent), with **`20` random items (`seed=42`, stratified across companies and labels: `MSFT=8, AMD=7, NKE=5`; `added=4, removed=5, materially_changed=5, unclear=5, unchanged=1`)** marked for manual grading.
- Generated local offline gitignored HTML grading page `data/risk_grading_20.html` (`139,540` bytes, `20` items, zero external requests, strict CSP `default-src 'none'`, HTML-escaped passages, zero `innerHTML` sinks, zero pre-filled grades, system verifier verdict/scores hidden until export; confirmed ignored by `.gitignore:16:data/`).

### Pending
- Manual grading of the `20` marked items in `data/risk_review_items.json` (and the earlier `18`-question `data/hand_grade_18_flash_lite.json`).
- User decision on the `31` already-stored Neon chunks containing `U+200E` / `U+009F` (left untouched).

## 2026-12-31 — Step 1 Cleanup: Sanitize 31 Chunks & Re-ingest AMD/NKE 10-Ks

### Done
- Added parameterized `update_sanitized_chunks()` helper in `src/filing_rag/db.py` with input/NUL/dimension/token-bound validation and unit test (`test_update_sanitized_chunks_validates_and_uses_parameterized_sql()`).
- Backed up (gitignored `data/backups/` with SHA-256 checksums) the `31` hidden-char chunks and the `2` EDGAR `10-K` filings (`439` chunk rows) prior to any DB write.
- Sanitized and re-embedded all `31` chunks (`CORNING_2020_10K`: `26`, `CORNING_2021_10K`: `4`, `JPMORGAN_2022_10K`: `1`): **`226` hidden chars removed**, **`0` hidden chars / `0` `U+200E`/`U+009F` remaining** across `26,086` chunks.
- Re-ingested `AMD_20251227_10K_EDGAR` (`24` sections, `224` chunks; stray `item_6` removed, `p2_item_6_reserved` captured) and `NKE_20260531_10K_EDGAR` (`24` sections, `217` chunks; `p2_item_6_reserved` captured). Updated `results/edgar_ingest_report.json` (`edgar_documents=9`, `edgar_chunks=1,668`, `chunks_ingested_this_run=1012`, `db_size_mb=160.05`, `documents=84`/`chunks=26,086` untouched).

## 2026-12-31 — Step 2: `risk-diff` CLI Command & XBRL Close-Out Results

### Done
- Added `risk-diff` CLI subcommand in `src/filing_rag/cli.py` (local-only by default, `--run-llm` gated by `--max-calls 50` unless `--allow-over-max`, `<15 RPM` default `4.5 s` interval, metadata-only `--output`, optional gitignored `--review-output`).
- Added `test_risk_diff_cli_local_only_and_max_calls_guard()` (`30` total tests passing with `pgvector` blocked, `ruff` clean).
- Saved zero-model-call replay of the MGM and MSFT XBRL close-out checks to `results/xbrl_closeout_checks.json`: MGM `total_assets` `$416,420,000` vs `$42,905,829,000` → `mismatch`; MSFT FY2023 `revenue` `$211,915,000,000` → `match`.

## 2026-12-31 — Step 3a: `tune/qfilter_v2` Evaluation & Config Freeze

### Done
- Added `qfilter_search_pages()` in `src/filing_rag/ablations.py` (fixed `k=rrf_k` bug caught during initial `tune` fallback run) with unit test (`31` total passing with `pgvector` blocked, `ruff` clean).
- Ran `keyword_or`, `vector_exact`, and `hybrid_rrf_k60` on `tune` (`50` q) with the exact same hardened v2 `qfilter` (`results/eval_tune_qfilter_v2.json`, `results/ranks_tune_qfilter_v2.json`):
  - `keyword_or`: `recall@5=0.2800`, `MRR@10=0.1838`, `doc@5=46/50`, `page@5=14/50`, `doc@10=48/50`, `page@10=21/50`, `mean=73.37 ms`, `p95=121.14 ms`, `err=0`.
  - `vector_exact`: `recall@5=0.4200`, `MRR@10=0.3417`, `doc@5=48/50`, `page@5=22/50`, `doc@10=49/50`, `page@10=30/50`, `mean=63.48 ms`, `p95=137.14 ms`, `err=0`.
  - `hybrid_rrf_k60`: `recall@5=0.3400`, `MRR@10=0.2452`, `doc@5=45/50`, `page@5=18/50`, `doc@10=49/50`, `page@10=28/50`, `mean=143.11 ms`, `p95=231.52 ms`, `err=0`.
- Frozen configuration written to `results/frozen_qfilter_v2_config.json` with SHA-256 hashes of `ablations.py`, `retrievers.py`, `embeddings.py`, and `config.py` before running `test` once.

## 2026-12-31 — Step 3b: Single Frozen `test/qfilter_v2` Evaluation (`c8c0d4b`)

### Done
- Ran `keyword_or`, `vector_exact`, and `hybrid_rrf_k60` once on `test` (`100` q, `23` companies) with the frozen v2 `qfilter` (`results/eval_test_qfilter_v2.json`, `results/ranks_test_qfilter_v2.json`, SHA-256 verified against `c8c0d4b`; **no tuning afterwards**):
  - Filter: `88/100` matched (`mean 1.35` docs), `12/100` fallback-to-all (`11` `no_company_match`, `1` `requested_year_not_indexed`), `gold_doc_in_filter=100/100`.
  - `keyword_or`: `recall@5=0.2900`, `MRR@10=0.2246`, `doc@5=90/100`, `page@5=32/100`, `doc@10=92/100`, `page@10=42/100`, `mean=86.44 ms`, `p95=239.98 ms`, `err=0`.
  - `vector_exact`: `recall@5=0.3950`, `MRR@10=0.3463`, `doc@5=94/100`, `page@5=44/100`, `doc@10=98/100`, `page@10=56/100`, `mean=63.86 ms`, `p95=135.39 ms`, `err=0`.
  - `hybrid_rrf_k60`: `recall@5=0.3850`, `MRR@10=0.3216`, `doc@5=95/100`, `page@5=45/100`, `doc@10=96/100`, `page@10=59/100`, `mean=154.88 ms`, `p95=361.94 ms`, `err=0`.
- Updated `results/table.md` with both `tune/qfilter_v2` and frozen `test/qfilter_v2` tables (preserving earlier baseline tables verbatim).

## 2026-12-31 — Step 4: OWASP LLM Top 10 (2026) Security Audit & Threat Model

### Done
- Cloned `grim-prompter` outside the repo (verified markdown/SVG only, zero executables) and produced a quick RAG threat model in gitignored `threat-model/2026-12-31-quick-rag/` (`SYSTEM_UNDER_REVIEW.md`, `report.md`) mapped to OWASP Top 10 for LLM Applications (2026).
- Fixed real findings from the audit and added regression tests (`test_step4_owasp_llm_security_regressions()`):
  - Added missing non-truncating `LocalEmbedder.embed_texts()` in `src/filing_rag/embeddings.py` (used by `risk-diff`, strips hidden chars, refuses `> 512` tokens) and lowered `risk-diff` passage split `max_chars` to `1,600`.
  - Fixed case-sensitive `</filing_section` escaping in `src/filing_rag/edgar.py` (`re.IGNORECASE` regex) and added `html.escape(..., quote=True)` for `<filing_section>` XML attributes.
  - Added strict string-type/length validation and hidden-char stripping for model citations/answer/reason in `answer_edgar_sections()`.
  - Added `top_k in [1, 50]`, `ticker`, and `form in ('10-K', '10-Q')` validation in `search_edgar_sections()`.
- Verified via code scan and runtime inspection: zero `subprocess`/`os.system`/`pickle`/`yaml.load`/`innerHTML`/`shell=True`/Gemini `tools`/URL API keys/f-string or `%` SQL across `src/`; installed `sentence-transformers==6.3.0` is not affected by CVE-2026-68770 (`os.path.exists` absent in `import_module_class`); `cryptography==51.0.1`, `pypdf==7.4.2`, `psycopg==3.3.11`.
- Recorded open least-privilege DB finding (not altered unprompted): live Neon `.env` role `neondb_owner` has `rolcreatedb=True`, `rolcreaterole=True`, `rolbypassrls=True`. Recommend a `SELECT`-only role for read-only CLI commands.

## 2026-12-31 — Steps 5–6: Full Scans, Push, CI & README Refresh

### Done
- Ran all free checks and scans (`2026-12-31`): `ruff format --check .` (`24 files already formatted`), `ruff check .` (`0` errors), `pytest` (`32 passed`, `pgvector` blocked), `bandit -r src -q` (`exit=0`), live `pip-audit` (`No known vulnerabilities found`), leak check (`59 files, failures=0`), and full-history `gitleaks` (`25 commits, no leaks found`).
- Pushed `30102d3..07140bc` to `origin/main`; GitHub Actions CI run `52935707181` passed (`14s`).
- Rewrote `README.md` to reflect current measured results and explicit limitations only (no AI assistant mentions).

### Pending
- Manual grading of `data/risk_grading_20.html` (`20` risk-diff items) and `data/hand_grade_18_flash_lite.json` (`18` answer items).
- Optional owner action: create a `SELECT`-only Postgres role for read-only CLI commands (`answer`, `edgar-answer`, `eval`).

## 2026-12-31 — Item 1: Read-Only Neon Role Wired (`DATABASE_READONLY_URL`)

### Done
- Added `database_readonly_url` / `require_readonly_db=True` (fail-closed, SSL-validated, hidden from `repr`) to `src/filing_rag/config.py`.
- Wired `eval`, `answer`, `edgar-answer`, and `compare-models` in `src/filing_rag/cli.py` to `DATABASE_READONLY_URL` exclusively; owner `DATABASE_URL` remains strictly for `ingest` / `edgar-ingest`.
- Added unit test `test_readonly_database_url_fails_closed_and_is_hidden_from_repr()` (`33` total passing with `pgvector` blocked).
- Verified live on Neon: `filing_rag_ro` has `rolsuper=False, rolcreatedb=False, rolcreaterole=False, rolbypassrls=False, rolcanlogin=True`; `SELECT` works on all `4` tables (`84`, `26,086`, `9`, `1,668`); `INSERT`, `UPDATE`, `DELETE`, and `CREATE TABLE` are blocked (both session read-only and grant-level checks verified below).

## 2026-12-31 — Item 2: Risk-Diff Diagnosis, Header/Context Fixes & Local Re-Match

### Done
- Analyzed all `10` `wrong` items from `data/risk_grades_20_export.json` (`8` correct, `10` wrong, `2` unsure; verifier already downgraded `4/10` wrong items as `unclear`):
  - `5/10` caused by running page headers (`"17\nPART I"`, `"2026 FORM 10-K 17\nTable of Contents"`, `"2025 FORM 10-K 21\nTable of Contents"`) splitting paragraphs mid-sentence (`MSFT:13`, `MSFT:32`, `NKE:5`, `NKE:13`, `NKE:17`).
  - `3/10` caused by one-sided `(none)` prompts hiding closest other-year passages (`MSFT:24`, `MSFT:31`, `AMD:26`).
  - `2/10` caused by 1-to-1 pairing missing adjacent/generalized passages (`AMD:2`, `AMD:22`).
- Measured similarity-downgrade impact on the prior `85` items (`15` other-`Item 1A` downgrades + `1` missing quote): `7` exact normalized substring (`NKE:5`, `NKE:17` graded `wrong`) vs **`8` similarity-only** (`MSFT:24`, `MSFT:32` graded `wrong`!). Kept similarity downgrade active as instructed.
- Fixed `src/filing_rag/risk_diff.py` (strip running headers, rejoin mid-sentence lowercase continuations and colon+bullet intros, attach top-3 closest other-year passages for `added`/`removed` and adjacent neighbors for `materially_changed` inside `<other_year_context>` with closing-tag escaping and rule-ID injection flags) and added non-truncating `LocalEmbedder.embed_texts_windowed()` in `src/filing_rag/embeddings.py` (wired in `cli.py` `risk-diff`). Tests: `34` passing with `pgvector` blocked, `ruff` clean.
- Re-ran local matching (`results/risk_diff_v2_local_summary.json`, `0` Gemini calls): total candidates dropped **`85 → 64`** (`MSFT: 29`, `AMD: 31`, `NKE: 4`; **`51` fresh** excluding old `20` passage texts).

### Pending Approval
- Awaiting OK on running **`64`** Gemini calls for Item 2 v2 (then building the fresh 20-item offline grading page from the new results excluding old 20 passage texts) and whether to keep or remove the similarity-only downgrade.

## 2026-12-31 — Item 3b/3c/3d Fast Retrieval Experiments (`tune/qfilter_v2`)

### Done
- Added `src/filing_rag/experiments.py` (prefix builder, metric-question/statement-page boost, whole-page pooling, `pypdf` layout table extractor, HyDE blender) and unit test `test_retrieval_experiment_helpers()` (`35` tests passing with `pgvector` blocked, `ruff` clean).
- Measured `3b`, `3c`, `3d` on `50` `tune` questions (`qfilter_v2`; baseline `0.4200 / 0.3417`; keep gate `recall@5 >= 0.4600` AND `MRR@10 >= 0.3417`; `results/item3_fast_experiments.json`):
  - `3c` whole-page pooling: **rejected** (`alpha=0.3`: `0.4400/0.3421`, `0.5`: `0.3500/0.3193`, `0.7`: `0.3500/0.3024`, `1.0`: `0.3300/0.2604`).
  - `3d` financial-statement page boost (metric questions only): **KEEP** (`0.02`: `0.4600/0.3564`, `0.04`: `0.4700/0.3620`, `0.06`: **`0.4700/0.3718`**, `doc@5=49/50`, `page@5=25/50`).
  - `3b` `pypdf` layout extraction (`272` dense-table top-30 candidate pages, `734` chunks, label-free): **KEEP** (**`0.4700/0.3620`**, `doc@5=49/50`, `page@5=25/50`).
- **`3g` HyDE query expansion** (`50/50` approved `gemini-3.1-flash-lite` calls, `0` errors, cached in gitignored `data/hyde_tune_cache.json`; `results/item3_3g_hyde_result.json`):
  - `hyde_weight=0.25`: `0.5800 / 0.4586` (`page@5=30/50`, `doc@10=50/50`, `page@10=38/50`, **KEEP**).
  - **`hyde_weight=0.50`**: **`0.6500 / 0.4952`** (`+0.2300 / +0.1535`, `doc@5=48/50`, `page@5=34/50`, `doc@10=50/50`, `page@10=40/50`, **KEEP**).
  - `hyde_weight=0.75`: `0.6000 / 0.4589` (`doc@5=49/50`, `page@5=32/50`, **KEEP**).
  - `hyde_weight=1.00`: `0.5500 / 0.3943` (`page@5=28/50`, **KEEP**).
- **`3a` prefixed `bge-small`** (`9,124` chunks across `28` `tune`-company docs in separate `chunks_prefixed_bge_small` table; `chunks` untouched; DB `175.09 MB`; `33m40s`; `results/item3_3a_result.json`):
  - `47` matched: `0.4043/0.3295 →` **`0.4574 / 0.3514`** (`+0.0531 / +0.0219`, `page@5: 20→23/47`, **KEEP**).
  - `50` total (3 fallback keep baseline): `0.4200/0.3417 →` **`0.4700 / 0.3623`** (`doc@10=50/50`, `page@10=33/50`, **KEEP**).
- **Item 4 blind model comparison** (`18` `tune` q, `qfilter_v2` top-5, `9/18` all gold pages present; `<= 20/day/model` hard cap incl. retries via gitignored `data/gemini_daily_quota_log.json`; `results/item4_model_compare_summary.{json,md}`; unanswerables **not** run, default model **not** switched):
  - `gemini-3.1-flash-lite`: `18/18` ok (`0` errors), `5` refusals, `6/18` auto-correct, `1,472.9 / 1,353.4 ms` (`18/20` calls).
  - `gemini-helium`: `13/18` ok (`5` errors: `3` `AnswerValidationError`, `1` `503`, `1` timeout), `4` refusals, `6/18` auto-correct, `60,102.0 / 61,323.7 ms` (`18/20` calls).
  - `gemini-4-hydrogen`: `17/18` ok (`1` `503` error), `8` refusals, `7/18` auto-correct, `23,103.6 / 9,405.5 ms` (`18/20` calls).
  - Blind offline HTML grading page created at gitignored `data/model_blind_grading_18.html`.
- **`3f` `BAAI/bge-reranker-base`** (`revision=2cfc18c9415c912f9d8155881c133215df768a70`, `50` `tune` q, `qfilter_v2` top-30 pool, non-truncating sliding windows, `chunks_split=1,305`, `max_pair_tokens_seen=512`, `total_pairs_scored=4,767`; `results/item3_3f_result.json`):
  - **REJECTED**: `recall@5=0.3400` (`-0.0800` vs `0.4200`), `MRR@10=0.2004` (`-0.1413` vs `0.3417`), `doc@5=49/50`, `page@5=18/50`, `doc@10=50/50`, `page@10=27/50`, `mean=47,107.75 ms`, `p95=73,296.36 ms`.
- **`3e` `BAAI/bge-base-en-v1.5`** (`768`-dim): **skipped** per user instruction (~90–100 min CPU estimate).

## 2026-12-31 — Item 2 v2 (`64` Calls) & Item 3 Combination Measurements (`tune` Only)

### Done
- **Risk-diff v2 (`64/64` `gemini-3.1-flash-lite` calls, `allow_fallback=False`, similarity downgrade kept, `<15 RPM`, checkpointed; `results/risk_diff_v2_summary.{json,md}`):**
  - `64` HTTP attempts, **`0` retries**, **`0` `refused`**, **`0` `failed`**, **`0` flagged candidates**, max `14` requests in any `60 s` window, mean `1,275.7 ms` / median `1,259.38 ms`.
  - Overall final labels: `added = 7`, `removed = 3`, `materially_changed = 33`, `unchanged = 18`, `unclear = 3` (`0` model-returned, `3` unverified similarity downgrades: `2` `MSFT`, `1` `AMD`, `0` `NKE` — down from `16` in v1), `46` non-`unchanged`.
  - Per company: `MSFT` (`29`): `2/0/18/7/2`; `AMD` (`31`): `5/3/14/8/1`; `NKE` (`4`): `0/0/1/3/0`.
  - Excluded `16` candidates overlapping the old `20` graded items by normalized passage text (including shifted `120`-char overlap), leaving `48` fresh candidates (`MSFT: 21`, `AMD: 23`, `NKE: 4`).
  - Built gitignored review file `data/risk_review_items_v2.json` and fresh offline grading page `data/risk_grading_20_v2.html` (`199,818` bytes, `20` items stratified `seed=42`, `0` old-20 overlap verified, `0` prefilled grades, strict CSP `default-src 'none'`, fresh `localStorage` key, HTML-escaped passages, `0` external refs / DOM sinks / visible verdict leaks). Both confirmed ignored via `git check-ignore`.
- **Item 3 combinations on `tune` (`50` q, `qfilter_v2`, `0` new Gemini calls, cached HyDE reused, read-only DB; keep gate per addition: `+0.02 recall@5` and no `MRR@10` drop; `results/item3_combos_tune.json`):**
  - `baseline_vector_qfilter_v2`: `0.4200 / 0.3417` (`doc@5=48/50`, `page@5=22/50`).
  - `3g` (`hyde_weight=0.50`): `0.6500 / 0.4952` (`+0.2300 / +0.1535`, `page@5=34/50`, `doc@10=50/50`, `page@10=40/50`, **KEEP**).
  - **`3g + 3d` (`+ fin-stmt boost 0.06`):** **`0.6700 / 0.5057`** (`+0.0200 / +0.0105` vs `3g`, `doc@5=48/50`, `page@5=35/50`, `doc@10=50/50`, `page@10=40/50`, `p95=1.81 ms`, **KEEP**).
  - `3g + 3d + 3a` (`+ prefixed bge-small`): `0.6300 / 0.4716` (`-0.0400 / -0.0341` vs `3g+3d`; `47`-matched subset: `0.6702/0.5031 → 0.6277/0.4668`, **REJECT**).
  - `3g + 3d + 3a + 3b` (`+ layout tables`): `0.6000 / 0.4672` (`-0.0300 / -0.0044` vs `3g+3d+3a`, **REJECT**).
  - Reference `3g + 3d + 3b` (no `3a`): `0.6500 / 0.5193` (`-0.0200` `recall@5`, `+0.0136` `MRR@10` vs `3g+3d`, **REJECT**).
- `test` split NOT run, `answer` retriever NOT changed, default models NOT switched, unanswerable tests NOT run.

## 2026-12-31 — Item 4 Blind Human Grades Summary (`model_blind_grades_18_export.json`)

### Done
- Copied `model_blind_grades_18_export.json` into gitignored `data/` (verified via `git check-ignore`).
- Kept `gemini-3.1-flash-lite` as default primary model; skipped unanswerable tests for `gemini-helium` and `gemini-4-hydrogen`.
- Saved counts, IDs, and page numbers only (no question, answer, or filing text) to `results/item4_blind_grades_summary.{json,md}`:
  - `gemini-3.1-flash-lite`: `11` correct, `3` wrong, `4` unsure (`0` errors, `5` refusals) — of the `11` correct: **`1` refusal** (`financebench_id_00822`, `model_refusal`), **`3` missing a gold page** (`00206`, `00822`, `00995`), `1` both (`00822`), **`8` answered with all gold pages present** (`100%` verified citations).
  - `gemini-helium`: `9` correct, `6` wrong, `3` unsure (`5` errors, `4` refusals; `1` correct refusal, `2` correct missing gold page).
  - `gemini-4-hydrogen`: `10` correct, `3` wrong, `5` unsure (`1` error, `8` refusals; `1` correct refusal, `2` correct missing gold page).

## 2026-12-31 — Frozen `3g+3d` `test` Run (`27bdc5a`) & Wiring Into `answer`

### Done
- Added `src/filing_rag/hyde.py` (tool-free, untrusted HyDE sanitization: `strip_hidden_chars`, NUL removal, `1,500`-char cap, rule-ID-only injection flags, embedding-only, fallback-safe, key redacted). Confirmed `apply_financial_statement_boost` (`3d`) uses only question text and retrieved page text (zero dataset labels).
- Froze `results/frozen_3g_3d_config.json` with SHA-256 hashes of all 6 source files and committed at `27bdc5a` **before** running `test`.
- Ran `test` ONCE (`100` q, `23` companies, **third** `test` evaluation after baseline and `qfilter_v2`; `100` approved `gemini-3.1-flash-lite` HyDE calls cached in gitignored `data/hyde_test_cache.json`; `results/eval_test_3g_3d.json`, `results/ranks_test_3g_3d.json`; **no tuning afterwards**):
  - **`recall@5 = 0.6900`** (vs `0.3100` baseline, `0.3950` `qfilter_v2`; `+0.2950` vs `qfilter_v2`)
  - **`MRR@10 = 0.5518`** (vs `0.2583` baseline, `0.3463` `qfilter_v2`; `+0.2055` vs `qfilter_v2`)
  - `doc@5 = 93/100`, **`page@5 = 74/100`** (`+30` vs `qfilter_v2`), `doc@10 = 96/100`, **`page@10 = 81/100`** (`+25` vs `qfilter_v2`)
  - `hyde_stats`: `100/100` used, `0` fallbacks, `0` flagged, `0` hidden chars removed, mean `1,334.19 ms` / p95 `2,006.74 ms`; DB mean `370.69 ms` / p95 `492.85 ms`, boost mean `0.66 ms`.
  - Note: `fallback_reasons: {"unknown": 12}` in `eval_test_3g_3d.json` stemmed from reading `reason` instead of `fallback_reason` from `infer_target_docs_from_question()` (`88` matched / `12` fallback identical to `qfilter_v2`).
- Gate passed (`0.6900 > 0.395` and `0.5518 >= 0.3463`), so wired `3g+3d` into `cli.py` `answer` (opt-out `--no-hyde`; falls back cleanly to plain `vector_exact` + `qfilter_v2` on HyDE failure; preserves unboosted raw similarity for `min_vector_similarity`). Added unit + CLI integration tests (`37` total).
- Updated `results/table.md` and `README.md` with measured results only (no AI assistant mentions; disclosed two prior `test` evaluations).

## 2026-12-31 — Risk-Diff v2 Manual Grades Summary & Close-Out Checks

### Done
- Copied `risk_grades_20_v2_export.json` from Downloads into gitignored `data/` (verified via `git check-ignore`).
- Saved counts-only summary (no filing text, quotes, summaries, or notes) to `results/risk_grades_20_v2_summary.{json,md}`:
  - Raw model labels (`20` items, `seed=42`): `11` correct, `7` wrong, `2` unsure, `0` ungraded (`11/18` decided).
  - Verifier-downgraded (`2` items, both raw `"added"`, both graded `wrong`): `MSFT:14`, `AMD:23`.
  - After verifier: **`11/16` decided items correct** (`5` wrong, `2` unsure, `2` downgraded).
- Updated `README.md` to state risk comparison is experimental (`11 of 16` decided items correct in the 20-item sample; `2` unsure, `2` downgraded; no AI assistant mentions).

### Done (Unanswerable Suites Re-Run With HyDE On)
- Ran both unanswerable suites (`10` easy + `10` hard = `20` questions) through the current `answer` pipeline (`3g` HyDE `w=0.50` + `3d` boost `0.06` + `qfilter_v2`, `allow_fallback=False`, `gemini-3.1-flash-lite`, `<15 RPM`, read-only DB; **`20` HyDE + `20` answer = `40` calls**, `0` errors):
  - Easy (`results/refusal_eval_hyde.json`): `similarity_threshold=0/10` (`top_raw_similarity` `0.6501–0.8627`, up from `0.4651` on `unans_01` without HyDE), **`model=10/10`**, `citation_check=0/10`, `not_refused=0/10`, `error=0/10`.
  - Hard (`results/hard_refusal_eval_hyde.json`): `similarity_threshold=0/10` (`top_raw_similarity` `0.7363–0.8232`), **`model=10/10`**, `citation_check=0/10`, `not_refused=0/10`, `error=0/10`.
  - Updated `README.md` with the measured results and limitation that HyDE lifts off-topic similarity past the `0.50` gate (`0/20` stopped pre-LLM; `20/20` refused by the model).
- Project close-out complete (`test` run frozen & disclosed, `answer` wired to `3g+3d`, read-only DB role verified, blind model grades + risk-diff v2 grades recorded, unanswerables verified with HyDE on).

## 2026-12-31 — `tune`-Only Retrieval Upgrades A, B & C (`src/filing_rag/upgrades.py`)

### Done (STRICTLY `50`-question `tune` split; `test` split NOT read or run; `answer` NOT yet changed)
- Diagnosed the `18` `tune` misses under `3g+3d+qfilter_v2`: `2`-digit `FY22` regex gap (`3` AMD misses), `10-Q`/`8-K` leakage on full-year questions (while `Q4_EARNINGS` holds `5` gold hits), multi-year comparative range leakage, and zero-company-mention `00822`; lexical search rescued `00995`, `01290:p10`, and `01912:p4` into top-`35`.
- Added clean, general, non-overfitting `src/filing_rag/upgrades.py` + unit/security test (`38` passing; fixed tag-escaping-before-truncation bug in `build_compact_page_snippet()` caught by test):
  - **Upgrade A (`infer_target_docs_v3` / `qfilter_v3` + `3g` + `3d`):** `gold_in_filter=50/50`, `mean_docs=1.72 → 1.32`, **`all@5: 32 → 35/50`**, `any@5: 35 → 37/50`, **`all@30: 43 → 46/50`**, `recall@5: 0.6700 → 0.7200`, `MRR@10: 0.5057 → 0.5289` (`p50=308 ms`, `p95=420 ms`).
  - **Upgrade B (`B_rrf_3_1_pgkw_k60` best of `7` RRF variants, `results/tune_upgrades_ab.json`):** hurt standalone `@5` (`29/50 all@5`, `30/50 any@5`, `recall@5=0.5900`, `MRR@10=0.4342`), **but** raised Stage-1 `top-30` ceiling to **`46/50 all@30`, `48/50 any@30`** (`96%`, rescuing `01290:p10` `#21` and `01912:p4` `#15`).
  - **Upgrade C (`rerank_pages_listwise_gemini`, `gemini-3.1-flash-lite`, `50/50` ok, `0` fallbacks, `0` flagged, `<15 RPM`, over `B_rrf_3_1_pgkw_k60` top-`30`; `results/tune_upgrade_c.json`):** **`all@5=35/50`**, **`any@5=40/50` (`80%`)**, `all@8=36/50` (`any@8=41/50`), **`recall@5=0.7500`**, **`MRR@10=0.6767`** (`+0.1710` vs baseline!), rerank `p50=991.87 ms` / `p95=1,421.34 ms`.
  - Remaining misses (`15/50`): `1` ranked `#6–#8` (`00678`), `10` in Stage-1 top-`30` but dropped by reranker (`4` of which are 2-page gold questions; schema allowed returning `< 5` pages such as `1`–`2`!), `4` not all-in-Stage-1 top-`30` (`00206`, `01290`, `01912`, `02119`).
  - Quota logged (`2026-12-31`): `gemini-3.1-flash-lite:listwise_rerank_tune = 50` (day total `322 < 500 RPD`).

## 2026-12-31 — Upgrade C v2 (`rerank_pages_listwise_gemini_v2`, `tune` Only)

### Done (STRICTLY `50`-question `tune` split; `test` split NOT read or run)
- Diagnosed the `10` Stage-1-present v1 reranker misses: `9/10` returned `< 5` IDs (`1–4`), `4/10` were multi-page gold questions (v1 picked `1` and dropped the other), and `11` gold pages suffered `1,200`-char truncation loss (e.g. `01911`: `0.45 → 0.99` token coverage at `2,400` chars).
- Implemented `rerank_pages_listwise_gemini_v2` in `src/filing_rag/upgrades.py` (`2,400`-char head+TF-weighted matched-window snippets with tag escaping before slicing, `minItems=maxItems=8` strict JSON schema, multi-statement priority prompt, deterministic Stage-1 backfill preserving original unboosted vector similarity scores) + unit test (`39` passing).
- Benchmarked over `B_rrf_3_1_pgkw_k60` top-`30` (`results/tune_upgrade_c_v2.json`; `50` `gemini-3.1-flash-lite` calls, `0` new HyDE calls, `6.0 s` spacing, `0` retries, `0` flagged pages; `3` transient fallbacks to Stage-1: `00464` `HTTP 503`, `07661` `HTTP 429`, `10285` `HTTP 429`):
  - **`all_gold@5 = 44/50` (`88%`)**, **`any_gold@5 = 45/50` (`90%`)**, `all_gold@8 = 44/50`, `any_gold@8 = 45/50`
  - **`recall@5 = 0.8900`** (`+0.2200` vs baseline `0.6700`, `+0.1400` vs v1 `0.7500`)
  - **`MRR@10 = 0.7600`** (`+0.2543` vs baseline `0.5057`, `+0.0833` vs v1 `0.6767`)
  - Reranker latency: `p50 = 1,239.55 ms`, `p95 = 1,701.63 ms`; `total_backfilled_slots = 29` (`24` from the `3` fallback calls + `5` on `02049`).
  - Remaining misses (`6/50`): `4` not all-in-Stage-1 top-`30` (`00206`, `01290`, `01912`, `02119`), `1` real reranker miss (`00995`), `1` `HTTP 429` fallback miss (`07661`).
  - Quota logged (`2026-12-31`): `gemini-3.1-flash-lite:listwise_rerank_v2_tune = 50` (day total **`372 / 500`**, `~128` remaining est.).

## 2026-12-31 — `gemini-3.5-flash-lite` Discovery & `18`-Question `tune` A/B

### Done (STRICTLY `tune` split; `test` split NOT read or run; production defaults unchanged)
- Listed `v1beta/models` (`75` total, `27` `flash`): **`gemini-3.5-flash-lite`** is available (plus `3.5-flash`, `3.6-flash`, `3.7-flash`, `3.8-flash`) and returned `HTTP 200` on a 1-call structured-JSON smoke probe.
- Ran apples-to-apples `18`-question `tune` A/B (`results/tune_model_ab_35_flash_lite.json`, exact same `qfilter_v2` top-5 pages as `item4_model_compare_store.json`, `temperature=0.0`, `allow_fallback=False`, `18` calls, `0` `429`s, `1` `HTTP 503`):
  - `gemini-3.1-flash-lite`: `18/18` ok (`0` err, `0` `429`), `5` refusals, `13/18` answered, `19/19` citations verified (`100%`), `auto_correct = 6/18` (`5/9` gold-in-top-5), `p50=1,316.99 ms` / `p95=2,617.44 ms`.
  - `gemini-3.5-flash-lite`: `17/18` ok (`1` `HTTP 503`, `0` `429`), `6` refusals, `11/18` answered, `15/15` citations verified (`100%`), `auto_correct = 9/18` (`8/9` gold-in-top-5), `p50=1,780.33 ms` / `p95=2,890.09 ms`.
- Diff check (key result): all `3` `auto_correct` gains (`00494`, `01163`, `01244`) were already human-graded `correct` on `3.1-flash-lite`; on **`04080`** (gold `3.46`), `3.5-flash-lite` gave **`3.48`** (worse arithmetic drift than `3.1`'s **`3.45`**; both passed `1.5%` auto-tolerance). `3.5` refused `00684` (better than `3.1`'s wrong answer) and `00206` (worse than `3.1`'s correct answer), and hit `503` on `00799`.
- Kept `gemini-3.1-flash-lite` as default primary; deterministic Python arithmetic is needed to fix `04080`.

## 2026-12-31 — Pure-AST Calculator (`calculator.py`) & Verifier v2 (`verifier_v2.py`)

### Done (STRICTLY `tune` split; `cli.py` defaults unchanged; `test` split NOT read or run)
- Added `src/filing_rag/calculator.py`: pure-AST `Decimal` evaluator (`ast.parse(..., mode="eval")`, never `eval`/`exec`, strict node/depth `<=12`/nodes `<=50`/chars `<=200`/exponent `<=10`/integer-only power, `ROUND_HALF_UP`).
- Added `src/filing_rag/verifier_v2.py`: anti-metric-substitution system prompt, structured `calculations` schema, operand quote + value grounding on verified cited pages, `> 0.005` abs / `> 0.2%` rel mismatch detection, deterministic answer reconciliation (`math_reconciled=True`), citation-completeness and `xbrl_mismatch` `"needs_review"` gates.
- Added unit tests (`41 passed`, `ruff` clean, `bandit` exit `0`, leak check clean).

### Failed / Blocked (Honest Report)
- Live `36`-call `tune` benchmark (`2 × 18`, `gemini-3.1-flash-lite`, `allow_fallback=False`) hit **`HTTP 400`** on all `36/36` calls because `step4_eval_verifier_v2.py` lacked fail-fast on HTTP `400` and `verifier_v2.py` did not yet include the redacted `error.message` snippet. Likely cause: nested `maxItems` (`5 × 12`) in `ANSWER_V2_RESPONSE_SCHEMA` (not yet confirmed live).
- Fixed: removed nested `maxItems` from `ANSWER_V2_RESPONSE_SCHEMA` (strict Python bounds remain enforced in `parse_answer_v2_json()`), added redacted `error.message` extraction on non-200 responses, and added fail-fast on HTTP `400/401/403/404`.
- Stopped immediately without making extra calls beyond the `36`-call cap. Daily quota logged (`2026-12-31`): `408` attempts recorded (`~92` remaining est. if `400`s counted against RPD).

### Done (Live Schema Smoke Probe & `36`-Call `tune` Benchmark — `e83392f` Schema Fix Confirmed)
- 1-call schema smoke probe on `gemini-3.1-flash-lite` returned **`HTTP 200`** (`verdict_status="pass"`, `cits="1/1"`, `calcs=1`, `1,189.5 ms`), confirming nested `maxItems` was the root cause of the earlier `HTTP 400`s.
- Ran `36`-call `tune` benchmark (`results/tune_verifier_v2_eval.json`, `2 × 18`, `allow_fallback=False`, `temperature=0.0`, `0` new HyDE/rerank calls, zero `test` split access):
  - **Baseline (`qfilter_v2 + v1`):** `9/18` gold-in-top-5, `13` answered / `5` refused / `0` err, `19/19` cit (`100%`), `0` calcs / `0` reconciled, `6/18` auto-correct, `p50=1,316.99 ms` / `p95=2,617.44 ms`.
  - **Pass 2 (`qfilter_v2 + verifier_v2`):** `9/18` gold-in-top-5, `11` answered / `7` refused / `0` err / `0` `needs_review`, `16/16` cit (`100%`), `3` calcs / `1` reconciled (**`04080`: `3.43 → 3.46`!**; **`00684`: refused cleanly!**), **`8/18` auto-correct** (`7/9` gold-in-top-5!), `p50=1,555.33 ms` / `p95=2,926.39 ms`.
  - **Full Preview (`Upgrade C v2 + verifier_v2`):** **`14/18` gold-in-top-5** (`+5`!), `14` answered / `2` refused / `2` `AnswerValidationError` (`00684`, `02119`) / `0` `needs_review`, `22/22` cit (`100%`), **`8` calcs / `4` answers reconciled** (`04080`: `3.43 → 3.46`; `03838`: `101.4 → 101.5`; `00790`: `0.845668 → 0.85`; `00799`: `0.5728 → 0.57`, `0.5311 → 0.53`), `8/18` auto-correct (`7/14` gold-in-top-5), `p50=1,643.80 ms` / `p95=3,689.38 ms`.
- Quota logged (`2026-12-31`, `gemini-3.1-flash-lite`): **`445 / 500`** (`~55` remaining est.).

## 2026-12-31 — Local V2 Diagnosis, Fixes & Production `cli.py` Wiring (`0` API Calls)

### Done (STRICTLY local; `0` Gemini API calls; `test` split NOT read or run)
- **Step 1 local diagnosis (`results/tune_verifier_v2_eval.json` / `data/verifier_v2_tune_store.json`):**
  - `00684` & `02119` (`AnswerValidationError`): exact rejected field could not be proven retroactively because the eval script recorded `error_type` only, not `str(exc)`. Hardened `parse_answer_v2_json()` against `None` fields and malformed optional arrays when `refused=True`.
  - Audited `7` gold-in-top-5 `auto_correct=False` items in Full Preview (`Upgrade C v2 + verifier_v2`): **`4` were `auto_correct` false negatives** (`00407`, `00563`, `00822`, `01163` — so `11/14 = 78.6%` gold-in-top-5 answers were genuinely correct); **`3` were real issues**: `00790` (wrong metric definition chosen), `00799` (JSON calcs right `0.57`/`0.53`, **prose wrongly wrote `"declined from 0.58 to 0.57"`**), and `00684` (`AnswerValidationError`).
- **Step 2 fixes:**
  - `src/filing_rag/verifier_v2.py`: safe `None`/optional-array handling on `refused=True`; `math_mismatch_detected` compares `claimed_result` against **both** `computed_exact` and `computed_rounded` (`ROUND_HALF_UP`) with `abs > 0.005 AND rel > 0.002` (eliminates false flags on `0.5728`/`0.845668`; note `03838` `101.4` vs `101.5` has `rel = 0.098% < 0.2%`, so it also stays unflagged, while `04080` `3.43` vs `3.46` still reconciles); added `calc_result_not_in_answer_text` (`needs_review`) guard to catch `00799`-style prose contradictions; added `citations` list to `AnswerV2Result.to_metadata_dict()`.
  - `src/filing_rag/upgrades.py`: added bounded exponential backoff + jitter (`max_retries=2`) for transient `429`/`503`/timeouts in `rerank_pages_listwise_gemini_v2()`, fail-fast without retrying on daily quota exhaustion (`_DAILY_QUOTA_RE`), and fallback to `fallback_candidates` (Upgrade A `qfilter_v3 + 3g + 3d`) preserving unboosted similarity scores.
- **Step 3 production wiring (`src/filing_rag/cli.py` `answer`):**
  - Default pipeline now runs Stage 1 (`infer_target_docs_v3` + HyDE `3g` + `weighted_reciprocal_rank_fusion([vec, kw], [3.0, 1.0], k=60, top_k=30)`), Stage 2 (`rerank_pages_listwise_gemini_v2` with fallback to Upgrade A `3d`-boosted top-`5` preserving unboosted similarity; opt-out `--no-rerank`), and Stage 3 (`GeminiAnswerV2Client` + model fallback loop + `citations`, `calculations_audit`, `verdict_status`, `gate_flags`, `xbrl_checks`). Preserves `--no-hyde`, `--no-question-filter`, `--no-xbrl`, `--no-fallback`, `--doc-name`, `DATABASE_READONLY_URL`, and `check_storage_under_limit()`.
- Added unit and end-to-end mocked CLI tests for refusal edge cases, unrounded math tolerance, `00799`-style prose guard, reranker retry/daily-quota fail-fast/Upgrade-A fallback, and full V2 CLI wiring + model fallback.

## 2027-01-01 — Frozen V2 `test` Split Evaluation (`9040fbd`, `201` PST RPD Calls)

### Done (NO tracked `src/` edits after freeze; NO tuning on `test`)
- Pre-freeze commit **`9040fbd`** (`9040fbdf3e567c8148bb39982fbbb7b387ab608d`, CI `53106104789` green): tightened `MATH_REL_TOL` from `0.002` to `0.0005` (`0.05%`) in `src/filing_rag/verifier_v2.py` with unit test (`45 passed`, `ruff`, `bandit`, `verify_no_text_leak.py`, `gitleaks` clean).
- Executed frozen `100`-question `test` split evaluation after midnight PST reset (`00:06 PST`, probe `HTTP 200` in `1,038.49 ms`; `allow_fallback=False`, `5.8s` pacing, `gemini-3.1-flash-lite`, reused `data/hyde_test_cache.json` with `0` new HyDE calls; **`test` evaluated `4` times total across project history**):
  - Saved metadata-only results to `results/test_v2_frozen_eval.json` (`verify_no_text_leak.py`: `89` files, `0` failures).
  - **Retrieval (`qfilter_v3 + HyDE 3g + B_rrf_3_1_pgkw_k60 + listwise v2`):**
    - `recall@5 = 0.8317` (vs `0.6900` prior `3g+3d`, `0.3950` `qfilter_v2`, `0.3100` baseline)
    - `MRR@10 = 0.7946` (vs `0.5518` prior `3g+3d`, `0.3463` `qfilter_v2`, `0.2583` baseline)
    - `all_gold@5 = 78/100`, `any_gold@5 = 88/100`, `all_gold@30 = 84/100`, `any_gold@30 = 91/100`, `doc_hit@5 = 97/100`, `page_hit@5 = 88/100`
    - `gold_doc_in_filter = 100/100` (`matched = 88`, `fallback_all = 12`: `11` `no_company_match`, `1` `requested_year_not_indexed`, `mean_filtered_docs = 11.18`)
    - `rerank_used_llm = 100/100` (`0` fallbacks, `10` backfilled slots, `0` flagged pages); DB `p50 = 130.65 ms` / `p95 = 400.22 ms`; rerank `p50 = 1,137.62 ms` / `p95 = 2,136.67 ms`
    - Miss buckets (`22`): `not_in_stage1_top30 = 14`, `in_stage1_top30_but_missed_by_reranker = 4`, `ranked_6_to_8_by_reranker = 2`, `wrong_company_no_filter_match = 2`
  - **Stage 3 (`GeminiAnswerV2Client`, `0` HTTP/API errors):**
    - `answered = 83`, `refused = 6`, `error = 11` (`AnswerValidationError` only)
    - `verdict_status`: `pass = 58`, `needs_review = 25`, `refused = 6`, `failed = 11`
    - Citations: **`137/138` (`99.28%`)** verified
    - Calculations: `52` executed, `9` answers `math_mismatch_detected`, `9` answers `math_reconciled`
    - `gate_flags`: `xbrl_mismatch = 12`, `calc_result_not_in_answer_text = 8`, `operand_ungrounded = 7`, `calculation_error = 1`, `incomplete_citation_verification = 1`
    - XBRL (`configured = true`): `match = 10`, `mismatch = 20`, `not_checkable = 125`
    - `score_answer_correctness()` (heuristic): `40/100` (`40.0%`), `36/78` (`46.2%`) on `all_gold_in_top5`; answer `p50 = 1,759.23 ms` / `p95 = 3,110.64 ms`
  - Exported gitignored `25`-item stratified blind grading sample (`data/test_v2_blind_grade_25.{json,csv}`, separate key `data/test_v2_blind_key_25.json`: `17` `pass`, `8` `needs_review`, `seed=42`).
  - PST quota (`2027-01-01`): `201/500` used (`1` probe + `100` rerank + `100` answer), `~299` remaining.

### Pending / Honest Limitations
- `11/100` Stage-3 calls raised `AnswerValidationError` (not fixed yet — frozen run kept untouched); `40/100` heuristic auto-score likely undercounts correct answers pending human blind grading of `data/test_v2_blind_grade_25.{json,csv}`.

## 2027-01-01 — Evidence Closure: Causal Ablation Ladder, Cold Latency & Resilience Suite (`src/` untouched vs `9040fbd`)

### Done (NO edits to `src/`; `git diff --quiet 9040fbd -- src/` verified)
- **Step 1 — Zero-LLM-cost `test` retrieval ablations (`results/test_retrieval_ablations.json`, `0` Gemini calls):**
  - `pg_keyword_only`: `0.1400` / `0.1277` (`page@5=15`, `all@5=13`, `doc@5=53`, `p50=247.88 ms`, `p95=440.82 ms`)
  - `hybrid_rrf_unfiltered_1_1`: `0.2200` / `0.1701` (`page@5=24`, `all@5=20`, `doc@5=73`, `p50=407.55 ms`, `p95=627.01 ms`)
  - `hybrid_rrf_unfiltered_3_1`: `0.3050` / `0.2253` (`page@5=33`, `all@5=28`, `doc@5=81`, `p50=407.55 ms`, `p95=627.01 ms`)
  - `vector_exact` (recorded baseline): `0.3100` / `0.2583` (`mean=299.80 ms`)
  - `qfilter_v3_vector_only`: `0.4050` / `0.3533` (`page@5=45`, `all@5=36`, `doc@5=94`, `p50=58.04 ms`, `p95=97.03 ms`)
  - `qfilter_v3_hybrid_rrf`: `0.4350` / `0.3505` (`page@5=50`, `all@5=37`, `doc@5=96`, `p50=127.82 ms`, `p95=210.38 ms`)
  - `qfilter_v3_hyde_rrf_stage1` (BEFORE rerank): `0.5700` / `0.4270` (`page@5=63`, `all@5=51`, `doc@5=93`, `p50=133.33 ms`, `p95=224.74 ms`)
  - `frozen_v2_full` (recorded `9040fbd`): **`0.8317` / `0.7946`** (`page@5=88`, `all@5=78`, `doc@5=97`, DB `p50=130.65`/`p95=400.22 ms`, rerank `p50=1,137.62`/`p95=2,136.67 ms`)
- **Step 2 — True uncached cold-start latency (`results/tune_cold_latency_20.json`, `20` stratified `tune` q, `seed=42`, `cache_hit_rate=0.0`, `60` Gemini calls, `allow_fallback=False`, `5.8s` pacing excluded):**
  - Environment: `16` logical CPU cores, Python `3.13.5`, `Windows-11-10.0.26300-SP0`, `BAAI/bge-small-en-v1.5` (CPU), Neon Postgres + pgvector (fresh conn/query), `gemini-3.1-flash-lite`, fresh empty XBRL cache.
  - `hyde_used=20/20`, `rerank_used_llm=20/20`, `answer_completed=17/20`, `answer_errors=3/20`.
  - Total cold E2E: **`p50=8,949.49 ms` (`8.95 s`), `p95=14,724.69 ms` (`14.72 s`)**, `mean=11,043.26 ms`, `min=7,109.70 ms`, `max=38,530.05 ms` (query 1 cold model load `28,026.77 ms`).
  - Stages (`p50`/`p95` ms): `hyde` `1,045.93`/`1,282.43`, `embed` `186.61`/`299.94`, `stage1_db` (incl. fresh conn + page text fetch) `3,747.72`/`4,610.52`, `rerank` `1,346.87`/`1,907.07`, `answer_gen` `1,811.32`/`2,952.57`, `deterministic_verify` (incl. cold SEC HTTP fetch) `89.83`/`2,674.30`.
  - PST quota (`2027-01-01`): `261/500` used (`~239` remaining).
- **Step 3 — Resilience & concurrency test suite (`tests/test_resilience.py`, `0` live calls):**
  - Added 4 deterministic mocked tests: 8-thread concurrent pipeline isolation, transient `429`/timeout backoff + daily-quota fail-fast + Upgrade A fallback, CLI fallback on primary timeout and `503`, and adversarial injection/malformed JSON/AST-escape/div-by-zero/weak-evidence gates.
- **Frozen `test` calculation & validation error audit (metadata counts only):**
  - `52` calculations: `match=34` (`65.4%`), `reconciled=9` (`17.3%`), `operand_ungrounded=8` (`15.4%`), `calculation_error=1` (`1.9%`, `BitXor`).
  - `11` `AnswerValidationError`s: `9` invalid operand name (`7` containing spaces, `2` starting with a digit), `1` operand count outside `1..12`, `1` `citation.quote` length check.

## 2027-01-01 — Blind Grade Summary & Executive `README.md` Update (`0` API Calls, `src/` Frozen)

### Done (NO edits to `src/`; `git diff --quiet 9040fbd -- src/` verified)
- Populated gitignored `data/test_v2_blind_grades_filled.csv` (`25` stratified `test` items, `seed=42`, with `citation_supports_claim`) and saved metadata-only `results/test_v2_blind_summary.json` (with exact `round_over_round_progression` keeping earlier `Item 1A` risk-diff rounds clearly distinguished from FinanceBench Q&A):
  - Overall (`25`): `22` correct, `2` wrong, `1` unsure (`#25`, FinanceBench Upjohn spin-off label discrepancy) → **`91.7%` excl. unsure** (`22/24`), **`88.0%` strict-to-gold** (`22/25`); citation support `yes=22`, `partial=2`, `no=1`.
  - `pass` (`17`): **`16` correct, `0` wrong, `1` unsure** → **`100.0%` excl. unsure**, **`94.1%` strict-to-gold**; citation support **`17/17` (`100.0%` strict `yes`)**.
  - `needs_review` (`8`): `6` correct, `2` wrong, `0` unsure (`75.0%`); caught **`2/2` wrong items** (`#6` via `operand_ungrounded` + `calc_result_not_in_answer_text`; `#11` via `xbrl_mismatch`); citation support `yes=5`, `partial=2`, `no=1`.
  - Population-weighted (`83` answered: `58` `pass`, `25` `needs_review`): **`92.5%` excl. unsure** (`0.9247`), **`88.4%` strict-to-gold** (`0.8836`).
  - `auto_correct` vs human (`25`): `14/14` precision (`0` false positives), `8` false negatives.
- Rewrote `README.md` with verbatim verified figures from `results/test_retrieval_ablations.json`, `results/tune_cold_latency_20.json`, `results/test_v2_frozen_eval.json`, `results/test_v2_blind_summary.json`, and `tests/test_resilience.py` (Mermaid architecture diagram, causal ablation ladder, citation grounding vs. semantic support, `52`-calc audit, cold vs. cached latency, security/CI, reproducible CLI commands, and honest limitations; zero AI coding-tool mentions).
