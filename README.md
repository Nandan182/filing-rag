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

Step 1 complete (ingest, baseline evaluation, own-filing tune evaluation, page health audit, hash-locked deps, and CI; no LLM answers or UI yet). See [PROJECT_LOG.md](PROJECT_LOG.md).
