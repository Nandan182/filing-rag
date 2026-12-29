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
