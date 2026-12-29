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
