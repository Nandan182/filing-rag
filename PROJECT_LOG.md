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
