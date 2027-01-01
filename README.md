# filing-rag

Production-oriented hybrid RAG and deterministic financial verification pipeline over SEC `10-K` / `10-Q` / `8-K` filings (`84` PDFs, `26,086` chunks, plus `9` isolated EDGAR HTML filings). Combines local `BAAI/bge-small-en-v1.5` embeddings (`384`-dim, pinned SHA `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `safetensors`, `trust_remote_code=False`), Neon Postgres (`pgvector` exact cosine scan + `tsvector` GIN), HyDE query expansion, weighted RRF, listwise Gemini reranking, a pure-AST `Decimal` calculator, SEC XBRL Company Facts verification, and strict citation/prose gates.

**Headline frozen `test` metrics (`9040fbd`, `100` questions across `23` unseen companies):**
- **Retrieval:** `recall@5 = 0.8317` (up from `0.3100` baseline, `+0.5217`), `MRR@10 = 0.7946` (up from `0.2583`, `+0.5363`), `all_gold@5 = 78/100`, `any_gold@5 = 88/100`, `doc_hit@5 = 97/100`.
- **String-level citation grounding (`test`, `100` q):** `137/138` (`99.28%`) verified.
- **Blind human-graded quality (`25` stratified `test` items from `83` answered):** **`91.7%`** overall excl. unsure (`22/24`; `88.0%` strict-to-gold `22/25`), population-weighted **`92.5%`** excl. unsure (`88.4%` strict-to-gold); **`100.0%`** (`16/16` excl. unsure; `94.1%` strict `16/17`) on `verdict_status == "pass"` with **`0/17` wrong answers passed** and **`17/17` (`100.0%`)** strict semantic citation support.
- **Deterministic math audit (`52` calculations):** `34` exact matches + `9` mismatches auto-reconciled (**`43/43 = 100.0%`** of grounded valid-AST calculations; `8` `operand_ungrounded`, `1` `calculation_error`).
- **Cold-start uncached latency (`20` stratified `tune` q, `cache_hit_rate = 0.0`):** `p50 = 8,949.49 ms` (`8.95 s`), `p95 = 14,724.69 ms` (`14.72 s`).

## Architecture

```mermaid
flowchart LR
    A["Ingestion<br/>84 SEC PDFs (pypdf)<br/>26,086 chunks (<=452 tok)"] --> B["Neon Postgres<br/>pgvector exact cosine<br/>+ tsvector GIN (RO role)"]
    Q["User Question"] --> S1["Stage 1: qfilter_v3<br/>+ HyDE (w=0.50, untrusted)<br/>+ Weighted RRF 3:1 (k=60)"]
    B --> S1
    S1 -->|"Top 30 pages<br/>(unboosted scores kept)"| S2["Stage 2: Listwise Reranker<br/>gemini-3.1-flash-lite<br/>2,400-char head+window, exact 8 IDs"]
    S2 -->|"Fallback: Upgrade A<br/>(qfilter_v3 + 3g + 3d)"| S3["Stage 3: verifier_v2<br/>Pure-AST Decimal calculator<br/>SEC XBRL + citation/prose gates"]
    S2 -->|"Top 5 pages"| S3
    S3 --> O["pass | needs_review | refused<br/>+ citations & math audit trace"]
```

- **Separate EDGAR HTML corpus (`edgar_documents` / `edgar_chunks`):** `9` filings (`MSFT`, `AMD`, `NKE`: latest `10-K`, latest `10-Q`, previous-year `10-K`), `1,668` chunks, kept completely separate from the `84`-filing PDF benchmark. PDF filings cite **1-based PDF page numbers**; HTML filings cite **sections** (`section_id`, `section_heading`, `anchor_id`, `block_index`, `char_start`–`char_end`, verbatim quote) — never invented page numbers.
- **Database size (`Neon` free tier `1 GB` / `700 MB` stop guard):** `175.09 MB` (`25.0%` of guard), including `chunks_prefixed_bge_small` (`9,124` ablation vectors from `3a`, unused by `answer`).
- **Least-privilege DB access:** `eval`, `answer`, `edgar-answer`, and `compare-models` require `DATABASE_READONLY_URL` (`filing_rag_ro`: `SELECT`-only, `rolsuper=False`, `INSERT`/`UPDATE`/`DELETE`/`CREATE TABLE` blocked). Owner `DATABASE_URL` is restricted to ingestion.

## Benchmark Provenance & Anti-Leakage Discipline

- **Dataset:** Public open sample of **FinanceBench** (`150` questions, `84` referenced PDFs, `157.86 MB`, `189/189` exact 1-based page alignment), licensed **`cc-by-nc-4.0`** (noncommercial use only).
- **Split (`seed=42`, company-grouped, zero overlap):** `50` `tune` questions (`9` companies) and `100` `test` questions (`23` unseen companies). All `84` filings remain searchable for every query unless filtered from question text alone.
- **Frozen evaluation commit:** `9040fbdf3e567c8148bb39982fbbb7b387ab608d` (`9040fbd`). No `src/` changes were made after freezing (`git diff --quiet 9040fbd -- src/` verified).
- **Test-split evaluation count (`4` total across project history):**
  1. `results/eval_test_baseline.json` (unfiltered Step 1 baseline)
  2. `results/eval_test_qfilter_v2.json` (`qfilter_v2` ablations)
  3. `results/eval_test_3g_3d.json` (`3g+3d` frozen at `27bdc5a`)
  4. `results/test_v2_frozen_eval.json` (Frozen V2 pipeline at `9040fbd`; deterministic zero-LLM-cost causal rows subsequently recorded in `results/test_retrieval_ablations.json` with zero tuning)
- **Privacy & leak prevention:** `data/`, PDFs, JSONL files, HyDE caches, blind-grading CSV/JSONs, backups, `threat-model/`, and `.env` are gitignored. Tracked `results/` files contain IDs, doc names, page numbers, counts, flags, latency, and aggregate scores only.

## Causal Retrieval Ablation Ladder (`100` `test` Questions)

All rows below come verbatim from [`results/test_retrieval_ablations.json`](results/test_retrieval_ablations.json), [`results/eval_test_baseline.json`](results/eval_test_baseline.json), and [`results/test_v2_frozen_eval.json`](results/test_v2_frozen_eval.json) (`0` Gemini calls for rows 1–7; `frozen_v2_full` recorded at `9040fbd`):

| Configuration | `recall@5` | `MRR@10` | `page_hit@5` | `all_gold@5` | `doc_hit@5` | DB `p50` / `p95` (ms) | Delta `recall@5` vs `vector_exact` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pg_keyword_only` (unfiltered OR `ts_rank(..., 32)`) | `0.1400` | `0.1277` | `15` | `13` | `53` | `247.88` / `440.82` | `-0.1700` |
| `hybrid_rrf_unfiltered_1_1` (`k=60`, pool `100`) | `0.2200` | `0.1701` | `24` | `20` | `73` | `407.55` / `627.01` | `-0.0900` |
| `hybrid_rrf_unfiltered_3_1` (`k=60`, pool `100`) | `0.3050` | `0.2253` | `33` | `28` | `81` | `407.55` / `627.01` | `-0.0050` |
| `vector_exact` (recorded baseline, unfiltered) | `0.3100` | `0.2583` | `—` | `—` | `—` | mean `299.80` | `0.0000` |
| `qfilter_v3_vector_only` (no HyDE, no rerank) | `0.4050` | `0.3533` | `45` | `36` | `94` | `58.04` / `97.03` | `+0.0950` |
| `qfilter_v3_hybrid_rrf` (`3:1` RRF, no HyDE, no rerank) | `0.4350` | `0.3505` | `50` | `37` | `96` | `127.82` / `210.38` | `+0.1250` |
| `qfilter_v3_hyde_rrf_stage1` (cached HyDE + RRF, pre-rerank) | `0.5700` | `0.4270` | `63` | `51` | `93` | `133.33` / `224.74` | `+0.2600` |
| **`frozen_v2_full` (`9040fbd`, `+` listwise v2 rerank)** | **`0.8317`** | **`0.7946`** | **`88`** | **`78`** | **`97`** | `130.65` / `400.22`\* | **`+0.5217`** |

\*Plus rerank `p50 = 1,137.62 ms` / `p95 = 2,136.67 ms` (`100/100` LLM rerank calls succeeded, `0` fallbacks, `10` backfilled slots, `0` flagged pages). Stage-1 top-30 ceiling: `all_gold@30 = 84/100`, `any_gold@30 = 91/100`; `gold_doc_in_filter = 100/100` (`88` matched, `12` fallback-to-all: `11` `no_company_match`, `1` `requested_year_not_indexed`). Miss buckets (`22/100`): `not_in_stage1_top30 = 14`, `in_stage1_top30_but_missed_by_reranker = 4`, `ranked_6_to_8_by_reranker = 2`, `wrong_company_no_filter_match = 2`.

Standalone `3g+3d` (`HyDE w=0.50` + `fin_stmt_boost 0.06` without RRF/rerank, [`results/eval_test_3g_3d.json`](results/eval_test_3g_3d.json)) achieved `recall@5 = 0.6900` / `MRR@10 = 0.5518` (`doc@5 = 93/100`, `page@5 = 74/100`); weighted RRF lowers top-5 precision slightly on its own (`0.5700`) but boosts the top-30 candidate pool so listwise v2 reranking reaches `0.8317` / `0.7946`. Earlier local cross-encoders (`cross-encoder/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base`) hurt `MRR@10` on `tune` and added `8–73 s` `p95` latency; `src/filing_rag/rerank.py` remains off by default.

## End-to-End Answer Accuracy, Coverage & Verification Audit

### Frozen `test` Pipeline Outcomes (`100` q, `gemini-3.1-flash-lite`, `allow_fallback=False`)

From [`results/test_v2_frozen_eval.json`](results/test_v2_frozen_eval.json) (`0` HTTP/API errors; `1` probe + `100` rerank + `100` answer = `201/500` PST RPD):

| Outcome / Metric | Count / Value |
| --- | --- |
| `verdict_status == "pass"` | `58` |
| `verdict_status == "needs_review"` | `25` |
| `verdict_status == "refused"` | `6` |
| `verdict_status == "failed"` (`AnswerValidationError`) | `11` (`0` HTTP/timeout errors) |
| Total answered (`pass` + `needs_review`) | `83` |
| String-level citation grounding (`verified / total`) | **`137/138` (`99.28%`)** |
| Heuristic `score_answer_correctness()` | `40/100` (`40.0%`); `36/78` (`46.2%`) on `all_gold_in_top5` |
| `gate_flags` counts (non-exclusive) | `xbrl_mismatch: 12`, `calc_result_not_in_answer_text: 8`, `operand_ungrounded: 7`, `calculation_error: 1`, `incomplete_citation_verification: 1` |
| SEC XBRL checks (`configured = true`) | `match: 10`, `mismatch: 20`, `not_checkable: 125` |

### Stratified Blind Human Audit (`25` of `83` Answered `test` Items, `seed=42`)

From [`results/test_v2_blind_summary.json`](results/test_v2_blind_summary.json) (grades recorded blind before joining `verdict_status` / `gate_flags`):

| Bucket | `n` | Correct | Wrong | Unsure | Accuracy (excl. unsure) | Strict-to-Gold (`#25` = wrong) | Citation Support (`yes` / `partial` / `no`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Overall** | `25` | `22` | `2` | `1`\* | **`91.7%`** (`22/24`) | **`88.0%`** (`22/25`) | `22` (`88.0%`) / `2` (`8.0%`) / `1` (`4.0%`) |
| `verdict_status == "pass"` | `17` | **`16`** | **`0`** | `1`\* | **`100.0%`** (`16/16`) | **`94.1%`** (`16/17`) | **`17` (`100.0%`)** / `0` / `0` |
| `verdict_status == "needs_review"` | `8` | `6` | `2` | `0` | **`75.0%`** (`6/8`) | **`75.0%`** (`6/8`) | `5` (`62.5%`) / `2` (`25.0%`) / `1` (`12.5%`) |

\*Item `#25` (`financebench_id_02419`, `pass`, `gate_flags=[]`) was graded `unsure` due to a FinanceBench gold-label discrepancy (Upjohn spin-off timing vs. Q2 2023 filing).

- **Population-weighted estimate across all `83` answered `test` items** (`58/83 = 0.6988` `pass`, `25/83 = 0.3012` `needs_review`): **`92.5%`** (`0.9247`) excluding unsure; **`88.4%`** (`0.8836`) strict-to-gold.
- **Zero wrong items slipped through `pass` (`0/17`):** both wrong answers were routed to `needs_review` (`#6` `financebench_id_00723` via `operand_ungrounded` + `calc_result_not_in_answer_text`; `#11` `financebench_id_01902` via `xbrl_mismatch`).
- **Heuristic auto-score calibration:** on the `25`-item sample, `score_answer_correctness()` had `14/14` precision (`0` false positives) and **`8` false negatives** (`8` human-`correct` answers marked `False`), accounting for the gap between `40/100` heuristic score and blind human accuracy.
- **String-level vs. semantic citation support:** automated quote verification checks exact substring or token overlap (`>= 0.85`), reaching `137/138` (`99.28%`) across `test`. Human semantic audit tests whether the cited quote actually entails the claim: `17/17` (`100.0%`) strict `yes` on `pass`, `22/25` (`88.0%`) strict `yes` (`24/25 = 96.0%` `yes+partial`) overall.

### Pure-AST `Decimal` Math Audit (`52` Executed Calculations on `test`)

`src/filing_rag/calculator.py` evaluates extracted formulas via `ast.parse(..., mode="eval")` and `decimal.Decimal` (`ROUND_HALF_UP`; never `eval`/`exec`; `MATH_ABS_TOL = 0.005`, `MATH_REL_TOL = 0.0005` checked against both exact and rounded values):

| Calculation Status | Count | Share of `52` | Outcome |
| --- | ---: | ---: | --- |
| `match` (clean exact match) | `34` | `65.4%` | Passed without reconciliation |
| `reconciled` (`math_mismatch_detected & auto-reconciled`) | `9` | `17.3%` | Deterministically corrected in displayed answer |
| `operand_ungrounded` | `8` | `15.4%` | Across `7` questions; flagged `needs_review`, not reconciled |
| `calculation_error` (`BitXor` `^` operator) | `1` | `1.9%` | Blocked by AST allowlist; flagged `needs_review` |
| **Total** | **`52`** | **`100.0%`** | **`43/43` (`100.0%`) of grounded valid-AST calcs verified; `43/52` (`82.7%`) overall** |

### Prior Task Comparison & Additional Evaluations

- **Verification progression context:** earlier `Item 1A` risk-comparison rounds (`20`-item EDGAR HTML samples, kept separate from FinanceBench Q&A) moved from Round 1 `44.4%` (`8/18`) model-alone / `57.1%` (`8/14` prior audit ratio) post-verifier to Round 2 `61.1%` (`11/18`) model-alone / `68.8%` (`11/16`) post-verifier ([`results/risk_grades_20_v2_summary.md`](results/risk_grades_20_v2_summary.md); `2` unsure, `2` downgraded items both graded `wrong`). On Frozen V2 FinanceBench Q&A (`25`-item stratified `test` sample), model-alone accuracy reached `91.7%` (`22/24`, excl. unsure; `88.0%` strict) and post-verifier `pass` reached `100.0%` (`16/16`, excl. unsure; `94.1%` strict).
- **Model selection (`18`-q `tune`, blind human-graded, [`results/item4_blind_grades_summary.md`](results/item4_blind_grades_summary.md)):** default `gemini-3.1-flash-lite` (`18/18` ok, `11/3/4` correct/wrong/unsure, `1,472.9 ms` mean) beat `gemini-4-hydrogen` (`17/18` ok, `10/3/5`, `23,103.6 ms`) and `gemini-helium` (`13/18` ok, `9/6/3`, `60,102.0 ms`); fallback order is `gemini-3.1-flash-lite → gemini-4-hydrogen`.
- **Unanswerable refusal suites (`gemini-3.1-flash-lite`, `40` calls with HyDE on, [`results/refusal_eval_hyde.json`](results/refusal_eval_hyde.json), [`results/hard_refusal_eval_hyde.json`](results/hard_refusal_eval_hyde.json)):** `20/20` refused by the model (`0` `not_refused`, `0` errors), though `0/20` were stopped pre-LLM by the `0.50` gate because HyDE lifts off-topic similarity to `0.6501–0.8627` (easy) and `0.7363–0.8232` (hard). Without HyDE, `1/10` easy and `0/10` hard triggered the `0.50` gate (`19/20` refused by the model).
- **SEC XBRL verification scope:** a `"match"` confirms only that a single figure agrees with SEC Company Facts for that exact CIK, US-GAAP concept, unit, and `start`/`end` dates — not that the whole answer is right ([`results/xbrl_closeout_checks.json`](results/xbrl_closeout_checks.json): MGM `financebench_id_00407` `$416,420,000` vs `$42,905,829,000` → `mismatch`; MSFT FY23 revenue `$211,915,000,000` → `match`).

## Cold-Start Uncached vs. Cached Latency

Measured on `20` stratified `tune` questions (`seed=42`, `cache_hit_rate = 0.0`, `allow_fallback=False`, `60` live Gemini calls, `5.8s` pacing sleep excluded; [`results/tune_cold_latency_20.json`](results/tune_cold_latency_20.json)):
- **Environment:** `16` logical CPU cores, Python `3.13.5`, `Windows-11-10.0.26300-SP0`, `BAAI/bge-small-en-v1.5` (CPU), Neon PostgreSQL + `pgvector` (fresh connection per query), `gemini-3.1-flash-lite`, fresh empty XBRL cache directory.
- **Outcomes:** `hyde_used = 20/20`, `rerank_used_llm = 20/20`, `answer_completed = 17/20`, `answer_errors = 3/20`.

| Stage / Run | `p50` (ms) | `p95` (ms) | Mean (ms) | Min (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hyde_ms` (live uncached) | `1,045.93` | `1,282.43` | `1,119.39` | `908.31` | `2,128.42` |
| `embed_ms` (local CPU) | `186.61` | `299.94` | `1,591.87` | `119.61` | `28,026.77`\* |
| `stage1_db_ms` (fresh Neon TLS conn + text fetch) | `3,747.72` | `4,610.52` | `3,939.00` | `3,446.88` | `4,833.17` |
| `rerank_ms` (live uncached) | `1,346.87` | `1,907.07` | `1,423.73` | `1,014.97` | `2,353.33` |
| `answer_gen_ms` (live uncached HTTP) | `1,811.32` | `2,952.57` | `2,031.53` | `1,147.09` | `4,895.37` |
| `deterministic_verify_ms` (incl. cold SEC HTTP fetch) | `89.83` | `2,674.30` | `937.75` | `5.42` | `4,368.94` |
| **Total cold uncached E2E (`tune`, `20` q)** | **`8,949.49`** | **`14,724.69`** | `11,043.26` | `7,109.70` | `38,530.05` |
| Cached-HyDE `test` Stage-1 DB (`100` q, reused conn) | `130.65` | `400.22` | `—` | `—` | `—` |
| Cached-HyDE `test` Rerank (`100` q) | `1,137.62` | `2,136.67` | `—` | `—` | `—` |
| Cached-HyDE `test` Answer + Verify (`100` q, warm XBRL) | `1,759.23` | `3,110.64` | `—` | `—` | `—` |

\*Query 1 included cold lazy `SentenceTransformer` model initialization (`28,026.77 ms`). Steady-state cold latency is dominated by opening a fresh TLS Neon connection and fetching full text for Stage-1 candidates (`3.75 s` `p50`).

## SWE Reliability, Security & Reproducibility

- **CI & tests (`.github/workflows/ci.yml`):** `permissions: contents: read`, `persist-credentials: false`, SHA-pinned actions, SHA-256 hash-locked `requirements-ci.lock` / `requirements-torch-cpu.lock` / `requirements.lock`. **`49` passing tests** (`pytest -q`), including [`tests/test_resilience.py`](tests/test_resilience.py): 8-thread concurrent pipeline isolation, transient `429`/timeout exponential backoff + daily-quota fail-fast + Upgrade A fallback, CLI fallback on timeout/`503`, prompt-injection escaping, malformed/truncated JSON rejection, AST-escape/div-by-zero rejection, and empty/low-similarity refusal gates.
- **Security controls (OWASP LLM Top 10 2026):** zero Gemini tools/agency; case-insensitive delimiter escaping (`<filing_page>`, `<candidate_page>`, `<filing_section>`, `<prev_risk>`, `<curr_risk>`, `<other_year_context>`); hidden-char stripping and heuristic rule-ID logging; untrusted HyDE text sanitized (`1,500`-char cap, embedding-only); strict schema/type/length/bounds checks (`2 MB` response cap, `700 MB` DB stop guard, `risk-diff --max-calls 50`); parameterized `psycopg` v3 SQL exclusively; read-only `DATABASE_READONLY_URL`; HTTPS host allowlists with redirects disabled; API keys in headers only and redacted from errors.
- **Static & leak scans:** `ruff format --check .`, `ruff check .`, `bandit -r src -q`, `verify_no_text_leak.py`, `pip-audit`, and full-history `gitleaks` (all clean).

### Reproduce Key Commands

```powershell
# 1. Install pinned environment & run offline checks (no DB or API keys required)
.venv\Scripts\ruff.exe check .
.venv\Scripts\ruff.exe format --check .
.venv\Scripts\pytest.exe -q

# 2. Ask one question via the production V2 pipeline (requires DATABASE_READONLY_URL + GEMINI_API_KEY)
filing-rag answer --question "What was AMD's quick ratio for FY22?"
# Opt-outs: --no-rerank | --no-hyde | --no-question-filter | --no-xbrl | --no-fallback

# 3. Verify a single numeric claim against SEC XBRL Company Facts (requires SEC_USER_AGENT)
filing-rag verify-xbrl --company Microsoft --metric revenue --value 211915000000 --unit USD --period-kind annual --period-start 2022-07-01 --period-end 2023-06-30

# 4. Ask over isolated EDGAR HTML filings (cites sections, never page numbers)
filing-rag edgar-answer --question "What were Microsoft's key cloud risks?" --ticker MSFT --form 10-K

# 5. Evaluate read-only retrieval baselines on the tuning split
filing-rag eval --split tune --scope both
```

## Honest Known Limitations

1. **Benchmark scale & reuse:** `150` public FinanceBench questions (`100` `test`, `cc-by-nc-4.0`). The `test` split was evaluated `4` times across project history (baseline, `qfilter_v2`, `3g+3d`, and frozen V2 `9040fbd`).
2. **Strict JSON validation rejections (`11/100` `test`):** `AnswerValidationError` broke down as `9` invalid operand names (`7` containing spaces, `2` starting with a digit against `^[A-Za-z_][A-Za-z0-9_]{0,47}$`), `1` operand count outside `1..12`, and `1` `citation.quote` length violation. Normalizing operand names and relaxing display-label coercion are clean v2.1 follow-ups (left unedited here to keep `9040fbd` frozen).
3. **Conservative `xbrl_mismatch` false flags:** in the `25`-item blind sample, `5` of `6` `xbrl_mismatch`-flagged items were human-graded `correct` (driven by GAAP tag/segment/definition differences, e.g., non-cash vs. GAAP working capital or segment totals).
4. **Free-tier quota & cold latency:** `gemini-3.1-flash-lite` free tier caps at `15 RPM` / `500 RPD` / `250K TPM`; uncached cold-start `p50` is `8.95 s` (`stage1_db_ms` `3.75 s` due to fresh Neon TLS connection + candidate page text fetch; pooling connections would cut DB time toward the `130.65 ms` reused-connection mark).
5. **PDF & HTML parsing limits:** `pypdf` lacks layout-aware table reconstruction for complex multi-column tables (`93/12,013` pages have `< 50` extracted chars, incl. `65` empty), and heuristic regexes cannot guarantee detection of novel indirect prompt injections (structural mitigation relies on zero LLM tools).
6. **HyDE similarity gate trade-off:** SEC-style HyDE passages raise off-topic similarity above `0.50` (`0/20` stopped pre-LLM on unanswerable suites), shifting refusal responsibility to the model (`20/20` refused).
7. **Experimental `Item 1A` risk comparison:** `11/16` decided kept items were graded correct in the `20`-item v2 sample (`2` unsure, `2` downgraded).

See [`PROJECT_LOG.md`](PROJECT_LOG.md) for chronological decisions, failed experiments, and exact run logs.
