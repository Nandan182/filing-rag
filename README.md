# filing-rag

Hybrid RAG page retrieval over SEC 10-K/10-Q filings using local `BAAI/bge-small-en-v1.5` embeddings (384-dim) and Neon Postgres (`pgvector` + `tsvector`).

> **Step 1 scope:** download, parse, tokenizer-sized chunking with 1-based page numbers, local embeddings, three retrievers (**keyword baseline**, **exact vector**, **hybrid RRF `k=60`**), and page-level evaluation (`recall@5`, `MRR@10`). No LLM answers or UI yet.

## Dataset Licence & Privacy

- Uses the open sample of **FinanceBench** (`150` questions, `84` referenced PDFs, `157.86 MB`).
- **Licence:** Hugging Face dataset card (`PatronusAI/financebench`) specifies **`cc-by-nc-4.0`** (noncommercial use only). GitHub root has no `LICENSE` file.
- **No dataset data is committed:** `data/`, PDFs, JSONL files, question text, and evidence text are excluded via `.gitignore` and never stored in Git.
- **Page indexing:** FinanceBench documents `evidence_page_num` as **0-indexed**; this repo normalizes page numbers to **1-based** (`evidence_page_num + 1`) and tests the conversion and PDF text alignment.

## Storage Estimate (Neon Free Tier: `1 GB` / project)

Without an HNSW index (exact cosine vector search), assuming ~`40,000` chunks:
- Chunk text + metadata: `~88 MB`
- `tsvector` + GIN index: `~60–90 MB`
- `vector(384)` column (`float32`): `~64 MB`
- **Estimated Neon total: `~210–250 MB`** (well under `1 GB`).

## Retrieval & Split Design

- **Chunking:** Sized with the `BAAI/bge-small-en-v1.5` tokenizer (`max_seq_length = 512`). Chunks are capped below `512` total tokens (including `[CLS]`/`[SEP]`) and verified for zero truncation.
- **Keyword baseline (built first):** Safely parameterized **OR** `tsquery` built from Postgres `to_tsvector('english', %(query)s)` lexemes (never `websearch_to_tsquery`, which ANDs terms), ranked with length-normalized `ts_rank(..., 32)`.
- **Vector retrieval:** Exact cosine distance (`<=>`) over `pgvector` (no HNSW index, zero approximation noise).
- **Hybrid retrieval:** Reciprocal Rank Fusion (RRF) with `k=60` over keyword and vector page rankings.
- **Company-grouped split (`seed=42`):** Questions are grouped strictly by company into `~50` tuning and `~100` final test questions so **no company appears in both splits**. **All documents remain searchable for every query.** Final test runs only after settings are frozen.

## Security Controls

- Secrets (`DATABASE_URL`) only from environment / gitignored `.env`; SSL (`sslmode=require`) enforced for Neon.
- Parameterized SQL exclusively (`psycopg`); zero string interpolation of untrusted text.
- Document text and query text treated strictly as untrusted data (no code execution).
- Download host allowlist (`https://raw.githubusercontent.com`), no redirects, per-file and total size caps, `%PDF-` magic check, and SHA-256 verification against a local manifest.
- Pinned dependencies in `requirements.txt` and `requirements-dev.txt`.

## Status

Step 1 scaffolding and pre-ingestion pipeline in progress (paused before Neon DB ingestion until `DATABASE_URL` is configured in `.env`). See [PROJECT_LOG.md](PROJECT_LOG.md).
