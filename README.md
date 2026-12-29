# filing-rag

Hybrid RAG page retrieval over SEC 10-K/10-Q filings using local `BAAI/bge-small-en-v1.5` embeddings (384-dim) and Neon Postgres (`pgvector` + `tsvector`).

> **Step 1 scope:** download, parse, tokenizer-sized chunking with 1-based page numbers, local embeddings, three retrievers (**keyword baseline**, **exact vector**, **hybrid RRF `k=60`**), and page-level evaluation (`recall@5`, `MRR@10`). No LLM answers or UI yet.

## Dataset Licence & Privacy

- Uses the open sample of **FinanceBench** (`150` questions, `84` referenced PDFs, `157.86 MB`).
- **Licence:** Hugging Face dataset card (`PatronusAI/financebench`) specifies **`cc-by-nc-4.0`** (noncommercial use only). GitHub root has no `LICENSE` file.
- **No dataset data is committed:** `data/`, PDFs, JSONL files, question text, and evidence text are excluded via `.gitignore` and never stored in Git.
- **Page indexing:** FinanceBench documents `evidence_page_num` as **0-indexed**; this repo normalizes page numbers to **1-based** (`evidence_page_num + 1`) and tests the conversion and PDF text alignment.

## Storage (Actual — Neon Free Tier: `1 GB` / project)

Without an HNSW index (exact cosine vector search), ingesting all `84` FinanceBench PDFs (`11,948` extracted pages, `26,086` chunks, `vector(384)` + `tsvector` GIN index):
- **Actual Neon database size:** **`146.41 MB`** (`14.6%` of the `1 GB` free tier)
- **Indexes on `chunks`:** `chunks_pkey`, `chunks_doc_name_page_num_chunk_index_key`, `chunks_tsv_gin_idx` (no HNSW/IVFFlat index)

## Retrieval & Split Design

- **Chunking:** Sized with the `BAAI/bge-small-en-v1.5` tokenizer (`max_seq_length = 512`, `448` content tokens, `64` overlap). Verified across all `26,086` chunks: **`max_observed_chunk_tokens = 452`** (zero truncation).
- **Page numbering:** FinanceBench `evidence_page_num` (0-indexed) normalized to 1-based (`evidence_page_num + 1`). Verified against extracted PDF text: **`189/189` exact page matches** (`0` shifted `-1`, `0` shifted `+1`, `0` below threshold).
- **Keyword baseline (built first):** Safely parameterized **OR** `tsquery` built from Postgres `to_tsvector('english', %(query)s)` lexemes (never `websearch_to_tsquery`, which ANDs terms), ranked with length-normalized `ts_rank(..., 32)`.
- **Vector retrieval:** Exact cosine distance (`<=>`) over `pgvector` (no HNSW index, zero approximation noise).
- **Hybrid retrieval:** Reciprocal Rank Fusion (RRF) with `k=60` (`candidate_pages=100`) over keyword and vector page rankings.
- **Company-grouped split (`seed=42`):** Questions grouped strictly by company into **`50` tuning (`9` companies)** and **`100` final test (`23` companies)** questions — **zero company overlap**. **All `84` documents remain searchable for every query.**

## Step 1 Baseline Results (Frozen Commit `c80b9c3`)

All runs queried Neon Postgres (`84` documents, `26,086` chunks, `146.41 MB`, `failed_or_partial_docs: []`, `0` query errors). No settings were tuned on the test split.

### Tuning Split (`50` questions, `9` companies)

| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` (any) | `doc@10` | `page@10` (any) | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1000` | `0.0657` | `25/50` | `5/50` | `26/50` | `9/50` | `364.15 ms` |
| `vector_exact` | **`0.3000`** | **`0.2247`** | `38/50` | `16/50` | `44/50` | `22/50` | `316.86 ms` |
| `hybrid_rrf_k60` | `0.1800` | `0.1202` | `32/50` | `9/50` | `41/50` | `17/50` | `676.72 ms` |

### Final Test Split (`100` questions, `23` companies, single frozen run)

| Retriever | `recall@5` | `MRR@10` | Mean Latency | Total Time | Errors |
| --- | --- | --- | --- | --- | --- |
| `keyword_or` | `0.1400` | `0.1277` | `392.10 ms` | `39.21 s` | `0` |
| `vector_exact` | **`0.3100`** | **`0.2583`** | `299.80 ms` | `29.98 s` | `0` |
| `hybrid_rrf_k60` | `0.2200` | `0.1701` | `733.15 ms` | `73.31 s` | `0` |

**Failed or unparsed documents:** `0/84` (`ADOBE_2022_10K` and the `38` owner-permission-encrypted SEC PDFs parsed cleanly once `cryptography==51.0.1` and empty-password `reader.decrypt("")` were enabled).

**Key finding from the baseline:** `hybrid_rrf_k60` trailed `vector_exact` on both splits because `keyword_or` uses content-only `ts_rank(..., 32)` without IDF weighting or `doc_name` (company/period) indexing, so frequent filing words (`million`, `fiscal`, `year`) dilute rare terms and pull wrong pages into top RRF ranks. Even `vector_exact` hits the right document (`doc@10 = 44/50`) much more often than the exact page (`page@10 = 22/50`).

## Security Controls

- Secrets (`DATABASE_URL`) only from environment / gitignored `.env`; SSL (`sslmode=require`) enforced for Neon.
- Parameterized SQL exclusively (`psycopg`); zero string interpolation of untrusted text.
- Document text and query text treated strictly as untrusted data (no code execution).
- Download host allowlist (`https://raw.githubusercontent.com`), no redirects, per-file and total size caps, `%PDF-` magic check, and SHA-256 verification against a local manifest.
- Pinned dependencies in `requirements.txt` (`56` pins) and `requirements-dev.txt` (`4` dev pins).

## Status

Step 1 complete (ingest + baseline evaluation done; no LLM answers or UI yet). See [PROJECT_LOG.md](PROJECT_LOG.md).
