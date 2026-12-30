"""CLI entry point for Step 1: download, prepare, ingest, and eval (no LLM answers/UI)."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from filing_rag.config import (
    DEFAULT_CANDIDATE_PAGES,
    DEFAULT_RRF_K,
    DEFAULT_SEED,
    DEFAULT_TARGET_TUNE,
    LOW_TEXT_CHAR_THRESHOLD,
    MAX_PARSE_SECONDS,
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
    get_completed_docs,
    get_corpus_counts,
    init_schema,
    upsert_document_and_chunks,
)
from filing_rag.downloader import download_financebench, verify_manifest
from filing_rag.embeddings import LocalEmbedder
from filing_rag.evaluate import evaluate_retriever_detailed, render_results_table_md
from filing_rag.pdf_chunker import (
    assert_no_truncated_chunks,
    build_page_health_report,
    chunk_page_tokens,
    parse_pdf_pages,
    verify_evidence_page_alignment,
)
from filing_rag.retrievers import (
    hybrid_rrf_search_pages,
    keyword_search_pages,
    vector_search_pages,
)
from filing_rag.text_safety import flag_prompt_injection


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
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    tok = embedder.tokenizer

    pages_by_doc: dict[str, dict[int, str]] = {}
    doc_statuses: list[dict[str, object]] = []
    parse_results = []
    total_pages = 0
    total_chunks = 0
    max_chunk_tokens = 0

    for entry in manifest["pdfs"]:
        parsed = parse_pdf_pages(entry["doc_name"], cfg.data_dir / entry["path"])
        parse_results.append(parsed)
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
    page_health = build_page_health_report(parse_results)
    failed = [d for d in doc_statuses if d["status"] != "ok"]
    summary = {
        "status": "ok",
        "model": cfg.embedding_model,
        "model_revision": cfg.embedding_revision,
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
        "page_health": page_health,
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


def _cmd_audit_pdfs(args: argparse.Namespace) -> int:
    """Read-only audit of local PDFs for low-text pages, hidden chars, and injection flags."""
    cfg = Config.from_env(require_db=False)
    manifest = verify_manifest(cfg.data_dir)
    results = [
        parse_pdf_pages(
            entry["doc_name"],
            cfg.data_dir / entry["path"],
            max_parse_seconds=args.max_parse_seconds,
            low_text_threshold=args.low_text_threshold,
        )
        for entry in manifest["pdfs"]
    ]
    report = build_page_health_report(results, low_text_threshold=args.low_text_threshold)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


_WORKER_EMBEDDER: LocalEmbedder | None = None
_WORKER_CFG: dict[str, Any] = {}


def _init_ingest_worker(
    embedding_model: str,
    embedding_revision: str,
    embedding_dim: int,
    max_model_tokens: int,
    chunk_content_tokens: int,
    chunk_overlap_tokens: int,
    batch_size: int,
    num_threads: int,
) -> None:
    global _WORKER_EMBEDDER, _WORKER_CFG
    import torch

    if num_threads > 0:
        torch.set_num_threads(num_threads)
    _WORKER_EMBEDDER = LocalEmbedder(
        embedding_model,
        revision=embedding_revision,
        expected_dim=embedding_dim,
        max_model_tokens=max_model_tokens,
    )
    _ = _WORKER_EMBEDDER.tokenizer  # load model once per worker
    _WORKER_CFG = {
        "chunk_content_tokens": chunk_content_tokens,
        "chunk_overlap_tokens": chunk_overlap_tokens,
        "max_model_tokens": max_model_tokens,
        "batch_size": batch_size,
    }


def _process_one_pdf_worker(
    entry: dict[str, Any],
    data_dir_str: str,
) -> tuple[dict[str, Any], Any, list[Any], list[list[float]], float]:
    if _WORKER_EMBEDDER is None:
        raise RuntimeError("Ingest worker embedder not initialized.")
    t0 = time.perf_counter()
    parsed = parse_pdf_pages(entry["doc_name"], Path(data_dir_str) / entry["path"])
    tok = _WORKER_EMBEDDER.tokenizer
    doc_chunks = []
    for pg in parsed.pages:
        doc_chunks.extend(
            chunk_page_tokens(
                pg,
                tok,
                max_content_tokens=_WORKER_CFG["chunk_content_tokens"],
                overlap_tokens=_WORKER_CFG["chunk_overlap_tokens"],
                max_model_tokens=_WORKER_CFG["max_model_tokens"],
            )
        )
    vectors = (
        _WORKER_EMBEDDER.embed_chunks(doc_chunks, batch_size=_WORKER_CFG["batch_size"])
        if doc_chunks
        else []
    )
    return entry, parsed, doc_chunks, vectors, time.perf_counter() - t0


def _commit_doc_with_retry(
    database_url: str,
    parsed: Any,
    sha256: str,
    doc_chunks: list[Any],
    vectors: list[list[float]],
    expected_dim: int,
) -> int:
    last_exc: Exception | None = None
    for attempt in range(2):
        conn = None
        try:
            conn = connect_postgres(database_url)
            return upsert_document_and_chunks(
                conn,
                parsed,
                sha256,
                doc_chunks,
                vectors,
                expected_dim=expected_dim,
            )
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(2.0)
                continue
            raise
        finally:
            if conn is not None:
                conn.close()
    if last_exc is not None:
        raise last_exc
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    try:
        cfg = Config.from_env(require_db=True)
    except ConfigError as exc:
        print(f"Paused before ingestion: {exc}")
        return 2

    manifest = verify_manifest(cfg.data_dir)

    # Open a short-lived connection to init schema and discover already-completed docs.
    conn = connect_postgres(cfg.database_url, ensure_vector_extension=True)
    try:
        init_schema(conn, embedding_dim=cfg.embedding_dim)
        completed = get_completed_docs(conn)
    finally:
        conn.close()

    total_docs = len(manifest["pdfs"])
    pending: list[dict[str, Any]] = []
    skipped = 0
    for entry in manifest["pdfs"]:
        prev = completed.get(entry["doc_name"])
        if not args.force and prev is not None and prev[0] == entry["sha256"] and prev[1] > 0:
            skipped += 1
        else:
            pending.append(entry)

    print(
        f"Ingest plan: total={total_docs} already_done={skipped} pending={len(pending)} "
        f"workers={args.workers} batch_size={args.batch_size}",
        flush=True,
    )

    failed_docs: list[dict[str, object]] = []
    chunks_ingested = 0
    done_count = skipped

    def _record_result(
        entry: dict[str, Any],
        parsed: Any,
        doc_chunks: list[Any],
        vectors: list[list[float]],
        elapsed_s: float,
    ) -> None:
        nonlocal chunks_ingested, done_count
        inserted = _commit_doc_with_retry(
            cfg.database_url,
            parsed,
            entry["sha256"],
            doc_chunks,
            vectors,
            cfg.embedding_dim,
        )
        chunks_ingested += inserted
        done_count += 1
        if parsed.status != "ok":
            failed_docs.append(
                {"doc_name": parsed.doc_name, "status": parsed.status, "error": parsed.error}
            )
        print(
            f"[{done_count}/{total_docs}] {parsed.doc_name}: "
            f"status={parsed.status} chunks={inserted} elapsed={elapsed_s:.1f}s",
            flush=True,
        )

    if pending:
        workers = max(1, int(args.workers))
        if workers == 1:
            _init_ingest_worker(
                cfg.embedding_model,
                cfg.embedding_revision,
                cfg.embedding_dim,
                cfg.max_model_tokens,
                cfg.chunk_content_tokens,
                cfg.chunk_overlap_tokens,
                args.batch_size,
                args.threads,
            )
            for entry in pending:
                _record_result(*_process_one_pdf_worker(entry, str(cfg.data_dir)))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_ingest_worker,
                initargs=(
                    cfg.embedding_model,
                    cfg.embedding_revision,
                    cfg.embedding_dim,
                    cfg.max_model_tokens,
                    cfg.chunk_content_tokens,
                    cfg.chunk_overlap_tokens,
                    args.batch_size,
                    args.threads,
                ),
            ) as executor:
                futures = [
                    executor.submit(_process_one_pdf_worker, entry, str(cfg.data_dir))
                    for entry in pending
                ]
                for fut in as_completed(futures):
                    _record_result(*fut.result())

    conn = connect_postgres(cfg.database_url)
    try:
        db_bytes = check_storage_under_limit(conn)
        counts = get_corpus_counts(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT doc_name, status, error FROM documents WHERE status <> 'ok'")
            db_failed = [
                {"doc_name": str(d), "status": str(s), "error": e} for d, s, e in cur.fetchall()
            ]
    finally:
        conn.close()

    print(
        json.dumps(
            {
                "status": "ok",
                "skipped_already_done": skipped,
                "chunks_ingested_this_run": chunks_ingested,
                "corpus_counts": counts,
                "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                "failed_or_partial_docs": db_failed or failed_docs,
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
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    id_to_vec = {r.financebench_id: embedder.embed_query(r.question) for r in subset}
    flagged_queries = []
    for rec in subset:
        q_flags = flag_prompt_injection(rec.question)
        if q_flags:
            flagged_queries.append({"financebench_id": rec.financebench_id, "rules": list(q_flags)})

    scopes: tuple[str, ...] = ("all", "own_filing") if args.scope == "both" else (args.scope,)
    reports: list[dict[str, Any]] = []
    ranks_payload: dict[str, Any] = {
        "split": args.split,
        "seed": plan.seed,
        "question_count": len(subset),
        "embedding_model": cfg.embedding_model,
        "embedding_revision": cfg.embedding_revision,
        "scopes": {},
    }

    conn = connect_postgres(cfg.database_url)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_name, status, error FROM documents WHERE status <> 'ok'")
            failed_docs = [
                {"doc_name": str(d), "status": str(s), "error": e} for d, s, e in cur.fetchall()
            ]
        db_bytes = check_storage_under_limit(conn)
        counts = get_corpus_counts(conn)

        for scope in scopes:
            kw_sum, kw_ranks = evaluate_retriever_detailed(
                "keyword_or",
                args.split,
                subset,
                lambda rec, k, _s=scope: keyword_search_pages(
                    conn,
                    rec.question,
                    top_k=k,
                    doc_name=rec.doc_name if _s == "own_filing" else None,
                ),
                scope=scope,
            )
            vec_sum, vec_ranks = evaluate_retriever_detailed(
                "vector_exact",
                args.split,
                subset,
                lambda rec, k, _s=scope: vector_search_pages(
                    conn,
                    id_to_vec[rec.financebench_id],
                    top_k=k,
                    doc_name=rec.doc_name if _s == "own_filing" else None,
                ),
                scope=scope,
            )
            hyb_sum, hyb_ranks = evaluate_retriever_detailed(
                f"hybrid_rrf_k{args.rrf_k}",
                args.split,
                subset,
                lambda rec, k, _s=scope: hybrid_rrf_search_pages(
                    conn,
                    rec.question,
                    id_to_vec[rec.financebench_id],
                    k=args.rrf_k,
                    candidate_pages=args.candidate_pages,
                    top_k=k,
                    doc_name=rec.doc_name if _s == "own_filing" else None,
                ),
                scope=scope,
            )
            report = {
                "split": args.split,
                "scope": scope,
                "seed": plan.seed,
                "question_count": len(subset),
                "all_docs_searchable": scope == "all",
                "corpus_counts": counts,
                "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                "flagged_queries": flagged_queries,
                "settings": {
                    "embedding_model": cfg.embedding_model,
                    "embedding_revision": cfg.embedding_revision,
                    "chunk_content_tokens": cfg.chunk_content_tokens,
                    "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
                    "rrf_k": args.rrf_k,
                    "candidate_pages": args.candidate_pages,
                    "vector_index": "none (exact cosine scan)",
                },
                "results": [kw_sum.to_dict(), vec_sum.to_dict(), hyb_sum.to_dict()],
                "failed_or_partial_docs": failed_docs,
            }
            reports.append(report)
            ranks_payload["scopes"][scope] = {
                "keyword_or": kw_ranks,
                "vector_exact": vec_ranks,
                f"hybrid_rrf_k{args.rrf_k}": hyb_ranks,
            }
    finally:
        conn.close()

    output_obj: dict[str, Any] = reports[0] if len(reports) == 1 else {"reports": reports}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output_obj, indent=2) + "\n", encoding="utf-8")
    if args.ranks_output is not None:
        args.ranks_output.parent.mkdir(parents=True, exist_ok=True)
        args.ranks_output.write_text(json.dumps(ranks_payload, indent=2) + "\n", encoding="utf-8")
    if args.table_output is not None:
        table_reports = list(reports)
        for frozen_path in args.include_frozen_json or []:
            frozen = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
            frozen = dict(frozen)
            frozen.setdefault("scope", "all")
            frozen["frozen_copy"] = True
            table_reports.append(frozen)
        args.table_output.parent.mkdir(parents=True, exist_ok=True)
        args.table_output.write_text(render_results_table_md(table_reports), encoding="utf-8")
    print(json.dumps(output_obj, indent=2))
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

    ap = sub.add_parser("audit-pdfs", help="Read-only PDF health report (low-text/hidden/flags).")
    ap.add_argument("--low-text-threshold", type=int, default=LOW_TEXT_CHAR_THRESHOLD)
    ap.add_argument("--max-parse-seconds", type=float, default=MAX_PARSE_SECONDS)
    ap.add_argument("--output", type=Path, default=None)
    ap.set_defaults(func=_cmd_audit_pdfs)

    ig = sub.add_parser("ingest", help="Embed and ingest into Neon Postgres (needs DATABASE_URL).")
    ig.add_argument("--batch-size", type=int, default=16)
    ig.add_argument("--workers", type=int, default=1)
    ig.add_argument("--threads", type=int, default=4)
    ig.add_argument("--force", action="store_true", help="Re-ingest docs already marked ok.")
    ig.set_defaults(func=_cmd_ingest)

    ev = sub.add_parser("eval", help="Evaluate keyword, vector, and hybrid RRF retrievers.")
    ev.add_argument("--split", choices=("tune", "test"), required=True)
    ev.add_argument("--scope", choices=("all", "own_filing", "both"), default="all")
    ev.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    ev.add_argument("--candidate-pages", type=int, default=DEFAULT_CANDIDATE_PAGES)
    ev.add_argument("--freeze-confirmed", action="store_true")
    ev.add_argument("--output", type=Path, default=None)
    ev.add_argument("--ranks-output", type=Path, default=None)
    ev.add_argument("--table-output", type=Path, default=None)
    ev.add_argument("--include-frozen-json", type=Path, action="append", default=None)
    ev.set_defaults(func=_cmd_eval)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
