"""CLI entry point for Step 1: download, prepare, ingest, and eval (no LLM answers/UI)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from filing_rag.config import (
    DEFAULT_CANDIDATE_PAGES,
    DEFAULT_RRF_K,
    DEFAULT_SEED,
    DEFAULT_TARGET_TUNE,
    Config,
    ConfigError,
)
from filing_rag.dataset import (
    build_company_split,
    load_financebench_jsonl,
    load_split_plan,
    save_split_plan,
)
from filing_rag.db import (
    check_storage_under_limit,
    connect_postgres,
    get_corpus_counts,
    init_schema,
    upsert_chunks_with_embeddings,
    upsert_document,
)
from filing_rag.downloader import download_financebench, verify_manifest
from filing_rag.embeddings import LocalEmbedder
from filing_rag.evaluate import evaluate_retriever
from filing_rag.pdf_chunker import (
    assert_no_truncated_chunks,
    chunk_page_tokens,
    parse_pdf_pages,
    verify_evidence_page_alignment,
)
from filing_rag.retrievers import (
    hybrid_rrf_search_pages,
    keyword_search_pages,
    vector_search_pages,
)


def _cmd_download(args: argparse.Namespace) -> int:
    cfg = Config.from_env(require_db=False)
    manifest = download_financebench(cfg.data_dir, commit_sha=args.commit_sha)
    print(
        json.dumps(
            {
                "status": "ok",
                "commit_sha": manifest["commit_sha"],
                "question_count": manifest["question_count"],
                "pdf_count": manifest["pdf_count"],
                "total_mb": round(manifest["total_bytes"] / (1024 * 1024), 2),
                "license": manifest["license"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    cfg = Config.from_env(require_db=False)
    manifest = verify_manifest(cfg.data_dir)
    records = load_financebench_jsonl(cfg.data_dir / manifest["jsonl"]["path"])

    split_path = cfg.data_dir / "splits.json"
    plan = build_company_split(records, target_tune=args.target_tune, seed=args.seed)
    save_split_plan(plan, split_path)

    embedder = LocalEmbedder(
        cfg.embedding_model,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    tok = embedder.tokenizer

    pages_by_doc: dict[str, dict[int, str]] = {}
    doc_statuses: list[dict[str, object]] = []
    total_pages = 0
    total_chunks = 0
    max_chunk_tokens = 0

    for entry in manifest["pdfs"]:
        parsed = parse_pdf_pages(entry["doc_name"], cfg.data_dir / entry["path"])
        doc_statuses.append(
            {
                "doc_name": parsed.doc_name,
                "page_count": parsed.page_count,
                "extracted_pages": len(parsed.pages),
                "status": parsed.status,
                "error": parsed.error,
            }
        )
        if parsed.pages:
            pages_by_doc[parsed.doc_name] = {p.page_num: p.text for p in parsed.pages}
            total_pages += len(parsed.pages)
            for pg in parsed.pages:
                chunks = chunk_page_tokens(
                    pg,
                    tok,
                    max_content_tokens=cfg.chunk_content_tokens,
                    overlap_tokens=cfg.chunk_overlap_tokens,
                    max_model_tokens=cfg.max_model_tokens,
                )
                seen_max = assert_no_truncated_chunks(
                    chunks, tok, max_model_tokens=cfg.max_model_tokens
                )
                if seen_max > max_chunk_tokens:
                    max_chunk_tokens = seen_max
                total_chunks += len(chunks)

    alignment = verify_evidence_page_alignment(records, pages_by_doc)
    failed = [d for d in doc_statuses if d["status"] != "ok"]
    summary = {
        "status": "ok",
        "model": cfg.embedding_model,
        "max_model_tokens": cfg.max_model_tokens,
        "chunk_content_tokens": cfg.chunk_content_tokens,
        "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "documents_total": len(doc_statuses),
        "documents_ok": sum(1 for d in doc_statuses if d["status"] == "ok"),
        "documents_partial_or_failed": failed,
        "extracted_pages": total_pages,
        "total_chunks": total_chunks,
        "max_observed_chunk_tokens": max_chunk_tokens,
        "page_alignment_1based": alignment,
        "split": {
            "seed": plan.seed,
            "tune_questions": len(plan.tune_ids),
            "test_questions": len(plan.test_ids),
            "tune_companies": len(plan.tune_companies),
            "test_companies": len(plan.test_companies),
            "disjoint_companies": len(set(plan.tune_companies) & set(plan.test_companies)) == 0,
        },
    }
    (cfg.data_dir / "prepare_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    try:
        cfg = Config.from_env(require_db=True)
    except ConfigError as exc:
        print(f"Paused before ingestion: {exc}")
        return 2

    manifest = verify_manifest(cfg.data_dir)
    embedder = LocalEmbedder(
        cfg.embedding_model,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    tok = embedder.tokenizer

    conn = connect_postgres(cfg.database_url, ensure_vector_extension=True)
    try:
        init_schema(conn, embedding_dim=cfg.embedding_dim)
        failed_docs: list[dict[str, object]] = []
        chunks_ingested = 0

        for idx, entry in enumerate(manifest["pdfs"], start=1):
            parsed = parse_pdf_pages(entry["doc_name"], cfg.data_dir / entry["path"])
            upsert_document(conn, parsed, entry["sha256"])
            if parsed.status != "ok":
                failed_docs.append(
                    {"doc_name": parsed.doc_name, "status": parsed.status, "error": parsed.error}
                )
            doc_chunks = []
            for pg in parsed.pages:
                doc_chunks.extend(
                    chunk_page_tokens(
                        pg,
                        tok,
                        max_content_tokens=cfg.chunk_content_tokens,
                        overlap_tokens=cfg.chunk_overlap_tokens,
                        max_model_tokens=cfg.max_model_tokens,
                    )
                )
            if doc_chunks:
                vectors = embedder.embed_chunks(doc_chunks, batch_size=args.batch_size)
                chunks_ingested += upsert_chunks_with_embeddings(
                    conn, doc_chunks, vectors, expected_dim=cfg.embedding_dim
                )
            print(
                f"[{idx}/{len(manifest['pdfs'])}] {parsed.doc_name}: "
                f"status={parsed.status} chunks={len(doc_chunks)}",
                flush=True,
            )

        db_bytes = check_storage_under_limit(conn)
        counts = get_corpus_counts(conn)
    finally:
        conn.close()

    print(
        json.dumps(
            {
                "status": "ok",
                "chunks_ingested": chunks_ingested,
                "corpus_counts": counts,
                "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                "failed_or_partial_docs": failed_docs,
            },
            indent=2,
        )
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.freeze_confirmed:
        print("Refusing to run final test split without --freeze-confirmed.")
        return 2

    try:
        cfg = Config.from_env(require_db=True)
    except ConfigError as exc:
        print(f"Cannot run eval: {exc}")
        return 2

    manifest = verify_manifest(cfg.data_dir)
    records = load_financebench_jsonl(cfg.data_dir / manifest["jsonl"]["path"])
    plan = load_split_plan(cfg.data_dir / "splits.json")
    target_ids = set(plan.tune_ids if args.split == "tune" else plan.test_ids)
    subset = [r for r in records if r.financebench_id in target_ids]

    embedder = LocalEmbedder(
        cfg.embedding_model,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    query_vecs = {r.financebench_id: embedder.embed_query(r.question) for r in subset}
    q_to_vec = {r.question: query_vecs[r.financebench_id] for r in subset}

    conn = connect_postgres(cfg.database_url)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_name, status, error FROM documents WHERE status <> 'ok'")
            failed_docs = [
                {"doc_name": str(d), "status": str(s), "error": e} for d, s, e in cur.fetchall()
            ]
        db_bytes = check_storage_under_limit(conn)
        counts = get_corpus_counts(conn)

        kw = evaluate_retriever(
            "keyword_or",
            args.split,
            subset,
            lambda q, k: keyword_search_pages(conn, q, top_k=k),
        )
        vec = evaluate_retriever(
            "vector_exact",
            args.split,
            subset,
            lambda q, k: vector_search_pages(conn, q_to_vec[q], top_k=k),
        )
        hyb = evaluate_retriever(
            f"hybrid_rrf_k{args.rrf_k}",
            args.split,
            subset,
            lambda q, k: hybrid_rrf_search_pages(
                conn,
                q,
                q_to_vec[q],
                k=args.rrf_k,
                candidate_pages=args.candidate_pages,
                top_k=k,
            ),
        )
    finally:
        conn.close()

    report = {
        "split": args.split,
        "seed": plan.seed,
        "question_count": len(subset),
        "all_docs_searchable": True,
        "corpus_counts": counts,
        "db_size_mb": round(db_bytes / (1024 * 1024), 2),
        "settings": {
            "embedding_model": cfg.embedding_model,
            "chunk_content_tokens": cfg.chunk_content_tokens,
            "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
            "rrf_k": args.rrf_k,
            "candidate_pages": args.candidate_pages,
            "vector_index": "none (exact cosine scan)",
        },
        "results": [kw.to_dict(), vec.to_dict(), hyb.to_dict()],
        "failed_or_partial_docs": failed_docs,
    }
    if args.output is not None:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="filing-rag Step 1 CLI (no LLM answers or UI).")
    sub = p.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download FinanceBench JSONL + referenced PDFs.")
    dl.add_argument("--commit-sha", default=None, help="Optional pinned 40-char commit SHA.")
    dl.set_defaults(func=_cmd_download)

    pr = sub.add_parser("prepare", help="Parse PDFs, verify chunks/pages, build split.")
    pr.add_argument("--seed", type=int, default=DEFAULT_SEED)
    pr.add_argument("--target-tune", type=int, default=DEFAULT_TARGET_TUNE)
    pr.set_defaults(func=_cmd_prepare)

    ig = sub.add_parser("ingest", help="Embed and ingest into Neon Postgres (needs DATABASE_URL).")
    ig.add_argument("--batch-size", type=int, default=32)
    ig.set_defaults(func=_cmd_ingest)

    ev = sub.add_parser("eval", help="Evaluate keyword, vector, and hybrid RRF retrievers.")
    ev.add_argument("--split", choices=("tune", "test"), required=True)
    ev.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    ev.add_argument("--candidate-pages", type=int, default=DEFAULT_CANDIDATE_PAGES)
    ev.add_argument("--freeze-confirmed", action="store_true")
    ev.add_argument("--output", type=Path, default=None)
    ev.set_defaults(func=_cmd_eval)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
