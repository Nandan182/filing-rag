"""CLI entry point for Step 1: download, prepare, ingest, and eval (no LLM answers/UI)."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from filing_rag.ablations import (
    keyword_search_pages_in_docs,
    vector_search_pages_in_docs,
    weighted_reciprocal_rank_fusion,
)
from filing_rag.answers import (
    AnswerValidationError,
    FallbackEvent,
    GeminiAnswerClient,
    LLMAPIError,
    RetrievedPage,
    _redact_secret,
    fetch_pages_text,
    score_answer_correctness,
)
from filing_rag.config import (
    DEFAULT_ANSWER_TOP_PAGES,
    DEFAULT_CANDIDATE_PAGES,
    DEFAULT_RRF_K,
    DEFAULT_SEED,
    DEFAULT_TARGET_TUNE,
    LOW_TEXT_CHAR_THRESHOLD,
    MAX_PARSE_SECONDS,
    Config,
    ConfigError,
    validate_model_order,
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
from filing_rag.edgar import (
    MAX_HTML_PARSE_SECONDS,
    TARGET_EDGAR_COMPANIES,
    SECSubmissionsClient,
    answer_edgar_sections,
    chunk_section_tokens,
    init_edgar_schema,
    parse_edgar_html,
    search_edgar_sections,
    upsert_edgar_document_and_chunks,
)
from filing_rag.embeddings import LocalEmbedder
from filing_rag.evaluate import evaluate_retriever_detailed, render_results_table_md
from filing_rag.experiments import apply_financial_statement_boost, blend_hyde_query_vector
from filing_rag.hyde import (
    FIN_STMT_BOOST,
    HYDE_MODEL,
    HYDE_TIMEOUT_SECONDS,
    HYDE_TOP_K_POOL,
    HYDE_WEIGHT,
    HyDEResult,
    generate_hyde_passage_safe,
)
from filing_rag.pdf_chunker import (
    assert_no_truncated_chunks,
    build_page_health_report,
    chunk_page_tokens,
    parse_pdf_pages,
    verify_evidence_page_alignment,
)
from filing_rag.retrievers import (
    PageHit,
    hybrid_rrf_search_pages,
    keyword_search_pages,
    vector_search_pages,
)
from filing_rag.risk_diff import (
    classify_risk_candidate_llm,
    match_risk_passages_locally,
    split_risk_passages,
)
from filing_rag.text_safety import flag_prompt_injection
from filing_rag.upgrades import (
    LISTWISE_DEFAULT_TOP_N,
    infer_target_docs_v3,
    rerank_pages_listwise_gemini_v2,
)
from filing_rag.verifier_v2 import GeminiAnswerV2Client
from filing_rag.xbrl import SECCompanyFactsClient, XBRLClaim, verify_claim_live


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
        cfg = Config.from_env(require_readonly_db=True)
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

    conn = connect_postgres(cfg.database_readonly_url)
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


def _cmd_answer(args: argparse.Namespace) -> int:
    """Answer one question using V2 retrieval (qfilter_v3+HyDE+RRF+rerank) and verifier_v2."""
    try:
        cfg = Config.from_env(require_readonly_db=True, require_gemini=True)
        models = validate_model_order(args.models.split(",")) if args.models else cfg.gemini_models
    except ConfigError as exc:
        print(f"Cannot run answer: {exc}")
        return 2

    embedder = LocalEmbedder(
        cfg.embedding_model,
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    orig_q_vec = embedder.embed_query(args.question)

    # Untrusted HyDE expansion (3g): embedding-only; falls back cleanly to orig_q_vec on failure.
    if args.no_hyde:
        hyde_res = HyDEResult(
            text="",
            used=False,
            model=HYDE_MODEL,
            latency_ms=0.0,
            fallback_reason="hyde_disabled",
        )
        q_vec = orig_q_vec
    else:
        hyde_res = generate_hyde_passage_safe(
            args.question,
            cfg.gemini_api_key,
            model=HYDE_MODEL,
            timeout_seconds=HYDE_TIMEOUT_SECONDS,
        )
        if hyde_res.used:
            try:
                hyde_vec = embedder.embed_texts_windowed([hyde_res.text])[0]
                q_vec = blend_hyde_query_vector(orig_q_vec, hyde_vec, hyde_weight=HYDE_WEIGHT)
            except Exception as exc:
                hyde_res = HyDEResult(
                    text="",
                    used=False,
                    model=hyde_res.model,
                    latency_ms=hyde_res.latency_ms,
                    hidden_chars_removed=hyde_res.hidden_chars_removed,
                    flagged_rules=hyde_res.flagged_rules,
                    fallback_reason=f"hyde_embed_failed:{type(exc).__name__}",
                )
                q_vec = orig_q_vec
        else:
            q_vec = orig_q_vec

    use_rerank = not getattr(args, "no_rerank", False)
    rrf_pool_k = max(args.top_pages, HYDE_TOP_K_POOL)
    stage1_pool = (
        max(args.top_pages, 50) if use_rerank else (rrf_pool_k if hyde_res.used else args.top_pages)
    )
    rerank_target_n = max(LISTWISE_DEFAULT_TOP_N, args.top_pages)
    retrieval_filter: dict[str, Any] = {"mode": "all", "matched_docs": None}
    kw_hits: list[PageHit] = []
    stage1_raw_hits: list[PageHit] = []

    conn = connect_postgres(cfg.database_readonly_url)
    try:
        check_storage_under_limit(conn)
        if args.doc_name:
            retrieval_filter = {"mode": "explicit_doc", "matched_docs": [args.doc_name]}
            vec_hits = vector_search_pages(conn, q_vec, top_k=stage1_pool, doc_name=args.doc_name)
            if use_rerank:
                kw_hits = keyword_search_pages(
                    conn, args.question, top_k=stage1_pool, doc_name=args.doc_name
                )
        elif not args.no_question_filter:
            with conn.cursor() as cur:
                cur.execute("SELECT doc_name FROM documents ORDER BY doc_name")
                indexed_docs = [str(r[0]) for r in cur.fetchall()]
            inferred, meta = infer_target_docs_v3(args.question, indexed_docs)
            if inferred is not None:
                retrieval_filter = {
                    "mode": "question_filter_v3",
                    "matched_docs": sorted(inferred),
                    **meta,
                }
                vec_hits = vector_search_pages_in_docs(conn, q_vec, inferred, top_k=stage1_pool)
                if use_rerank:
                    kw_hits = keyword_search_pages_in_docs(
                        conn, args.question, inferred, top_k=stage1_pool
                    )
            else:
                retrieval_filter = {"mode": "fallback_all", "matched_docs": None, **meta}
                vec_hits = vector_search_pages(conn, q_vec, top_k=stage1_pool)
                if use_rerank:
                    kw_hits = keyword_search_pages(conn, args.question, top_k=stage1_pool)
        else:
            vec_hits = vector_search_pages(conn, q_vec, top_k=stage1_pool)
            if use_rerank:
                kw_hits = keyword_search_pages(conn, args.question, top_k=stage1_pool)

        raw_score_by_page = {(h.doc_name, h.page_num): h.score for h in vec_hits}
        if use_rerank and (vec_hits or kw_hits):
            fused = weighted_reciprocal_rank_fusion(
                [vec_hits, kw_hits],
                [3.0, 1.0],
                k=DEFAULT_RRF_K,
                top_k=rrf_pool_k,
            )
            stage1_raw_hits = [
                PageHit(
                    doc_name=h.doc_name,
                    page_num=h.page_num,
                    score=raw_score_by_page.get((h.doc_name, h.page_num), 0.0),
                    rank=idx,
                )
                for idx, h in enumerate(fused, start=1)
            ]

        # Single batched DB fetch for both Upgrade A fallback ordering and Stage-2 snippets.
        fetch_seen: set[tuple[str, int]] = set()
        to_fetch: list[PageHit] = []
        for h in (*vec_hits, *stage1_raw_hits):
            key = (h.doc_name, h.page_num)
            if key not in fetch_seen:
                fetch_seen.add(key)
                to_fetch.append(h)
        fetched_pages = fetch_pages_text(conn, to_fetch) if to_fetch else []
    finally:
        conn.close()

    pages_by_key = {(p.doc_name, p.page_num): p for p in fetched_pages}
    page_texts = {k: p.text for k, p in pages_by_key.items()}
    if hyde_res.used and fetched_pages:
        # Label-free 3d boost ranks Upgrade A fallback while preserving unboosted similarity.
        boosted_hits = apply_financial_statement_boost(
            vec_hits,
            page_texts,
            args.question,
            boost=FIN_STMT_BOOST,
            top_k=rerank_target_n,
        )
        upgrade_a_raw_hits = [
            PageHit(
                doc_name=h.doc_name,
                page_num=h.page_num,
                score=raw_score_by_page.get((h.doc_name, h.page_num), 0.0),
                rank=idx,
            )
            for idx, h in enumerate(boosted_hits, start=1)
        ]
    else:
        upgrade_a_raw_hits = list(vec_hits[:rerank_target_n])

    timeout_s = args.timeout_seconds or cfg.gemini_timeout_seconds
    rerank_meta: dict[str, Any] = {
        "enabled": use_rerank,
        "used_llm": False,
        "model": models[0],
        "latency_ms": 0.0,
        "backfilled_count": 0,
        "fallback_reason": "" if use_rerank else "rerank_disabled",
        "flagged_page_count": 0,
    }
    if use_rerank and stage1_raw_hits:
        rerank_res = rerank_pages_listwise_gemini_v2(
            args.question,
            stage1_raw_hits,
            page_texts,
            cfg.gemini_api_key,
            model=models[0],
            top_n=rerank_target_n,
            timeout_seconds=timeout_s,
            fallback_candidates=upgrade_a_raw_hits,
        )
        final_hits = list(rerank_res.hits[: args.top_pages])
        rerank_meta = {
            "enabled": True,
            "used_llm": rerank_res.used_llm,
            "model": rerank_res.model,
            "latency_ms": rerank_res.latency_ms,
            "backfilled_count": rerank_res.backfilled_count,
            "fallback_reason": rerank_res.fallback_reason,
            "flagged_page_count": len(rerank_res.flagged_pages),
        }
        boost_applied = FIN_STMT_BOOST if (hyde_res.used and not rerank_res.used_llm) else 0.0
    else:
        final_hits = list(upgrade_a_raw_hits[: args.top_pages])
        boost_applied = FIN_STMT_BOOST if hyde_res.used else 0.0

    # Rebuild RetrievedPage with exact unboosted raw similarity score for the refusal gate.
    pages = [
        RetrievedPage(
            doc_name=h.doc_name,
            page_num=h.page_num,
            score=h.score,
            rank=idx,
            text=pages_by_key[(h.doc_name, h.page_num)].text,
        )
        for idx, h in enumerate(final_hits, start=1)
        if (h.doc_name, h.page_num) in pages_by_key
    ]

    xbrl_client: SECCompanyFactsClient | None = None
    xbrl_reason = "sec_user_agent_not_configured"
    if not args.no_xbrl:
        try:
            xbrl_client = SECCompanyFactsClient(cfg.sec_user_agent, cfg.data_dir / "sec_cache")
            xbrl_reason = ""
        except ConfigError:
            xbrl_client = None
            xbrl_reason = "sec_user_agent_not_configured"
    else:
        xbrl_reason = "xbrl_disabled"

    min_sim = args.min_similarity if args.min_similarity is not None else cfg.min_vector_similarity
    candidate_models = models if not args.no_fallback else (models[0],)
    attempted_models: list[str] = []
    fallback_events: list[FallbackEvent] = []
    result = None
    last_exc: Exception | None = None

    for idx, model_name in enumerate(candidate_models):
        next_model = candidate_models[idx + 1] if idx + 1 < len(candidate_models) else None
        client = GeminiAnswerV2Client(
            cfg.gemini_api_key,
            model=model_name,
            timeout_seconds=timeout_s,
            min_vector_similarity=min_sim,
        )
        try:
            res = client.answer(
                args.question,
                pages,
                xbrl_client=xbrl_client,
                xbrl_unavailable_reason=xbrl_reason,
            )
            if res.model_used != "none":
                attempted_models.append(model_name)
            result = res
            break
        except (LLMAPIError, AnswerValidationError) as exc:
            attempted_models.append(model_name)
            last_exc = exc
            safe_reason = _redact_secret(str(exc), cfg.gemini_api_key)[:160]
            fallback_events.append(
                FallbackEvent(
                    from_model=model_name,
                    to_model=next_model,
                    reason=safe_reason,
                    status_code=exc.status_code if isinstance(exc, LLMAPIError) else None,
                    is_timeout=exc.is_timeout if isinstance(exc, LLMAPIError) else False,
                    latency_ms=0.0,
                )
            )
            if next_model is None:
                break

    if result is None:
        err_msg = _redact_secret(str(last_exc or "All models failed."), cfg.gemini_api_key)
        print(
            json.dumps(
                {
                    "refused": True,
                    "refusal_reason": "all_models_failed",
                    "verdict_status": "failed",
                    "error_type": type(last_exc).__name__ if last_exc else "LLMAPIError",
                    "error": err_msg[:200],
                    "attempted_models": attempted_models,
                    "fallback_used": len(attempted_models) > 1,
                    "fallback_events": [asdict(ev) for ev in fallback_events],
                    "retrieval_filter": retrieval_filter,
                    "hyde": hyde_res.to_metadata_dict(),
                    "rerank": rerank_meta,
                },
                indent=2,
            )
        )
        return 1

    out = result.to_metadata_dict(include_answer_text=True)
    out["attempted_models"] = attempted_models
    out["fallback_used"] = bool(fallback_events and result.model_used != "none")
    out["fallback_events"] = [asdict(ev) for ev in fallback_events]
    out["retrieval_filter"] = retrieval_filter
    out["hyde"] = hyde_res.to_metadata_dict()
    out["stage1_rrf"] = {
        "enabled": use_rerank,
        "weights": [3.0, 1.0] if use_rerank else [],
        "k": DEFAULT_RRF_K if use_rerank else 0,
        "pool_size": rrf_pool_k if use_rerank else 0,
        "candidates_count": len(stage1_raw_hits),
    }
    out["rerank"] = rerank_meta
    out["fin_stmt_boost"] = boost_applied
    print(json.dumps(out, indent=2))
    return 0


def _render_model_comparison_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Gemini Model Comparison (Tuning Split Only)",
        "",
        f"Sample: `{summary['sample_count']}` tuning questions (identical retrieved pages and prompt per model; fallback disabled for apples-to-apples measurement).",
        "No question text, evidence text, answer text, or secrets are stored here.",
        "",
        "| Model | Attempted | Succeeded | Correct | Citation Verified (all) | Refusals | Mean Latency | Errors (429 / 503 / Timeout / Other) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["models"]:
        errs = row["errors"]
        lines.append(
            f"| `{row['model']}` "
            f"| `{row['attempted']}` "
            f"| `{row['succeeded']}` "
            f"| `{row['correct_count']}/{row['attempted']}` (`{row['correct_rate']:.1%}`) "
            f"| `{row['all_citations_verified_count']}/{row['answered_count']}` "
            f"| `{row['refusal_count']}` "
            f"| `{row['mean_latency_ms']:.0f} ms` "
            f"| `{errs['http_429']}` / `{errs['http_503']}` / `{errs['timeout']}` / `{errs['other']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _cmd_compare_models(args: argparse.Namespace) -> int:
    """Resumable comparison of Gemini models on tuning questions using identical pages/prompt."""
    if args.split != "tune":
        print("Refusing to run model comparison on non-tune split.")
        return 2
    try:
        cfg = Config.from_env(require_readonly_db=True, require_gemini=True)
        models = validate_model_order(args.models.split(",")) if args.models else cfg.gemini_models
    except ConfigError as exc:
        print(f"Cannot run compare-models: {exc}")
        return 2

    manifest = verify_manifest(cfg.data_dir)
    records = load_financebench_jsonl(cfg.data_dir / manifest["jsonl"]["path"])
    plan = load_split_plan(cfg.data_dir / "splits.json")
    tune_ids = set(plan.tune_ids)
    by_id = {r.financebench_id: r for r in records if r.financebench_id in tune_ids}

    if args.sample_ids is not None:
        selected_ids = json.loads(args.sample_ids.read_text(encoding="utf-8"))
        subset = [by_id[i] for i in selected_ids if i in by_id]
    else:
        subset = [by_id[i] for i in sorted(by_id)]
        if args.max_questions is not None:
            subset = subset[: args.max_questions]

    if not subset:
        print("No tuning questions selected.")
        return 2

    checkpoint_path: Path = args.checkpoint
    state: dict[str, Any] = {}
    if checkpoint_path.is_file():
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    # Fetch the exact same retrieved pages once per question (kept in memory; IDs/scores cached).
    embedder = LocalEmbedder(
        cfg.embedding_model,
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    pages_by_id: dict[str, list[Any]] = {}
    conn = connect_postgres(cfg.database_readonly_url)
    try:
        check_storage_under_limit(conn)
        for rec in subset:
            q_vec = embedder.embed_query(rec.question)
            hits = vector_search_pages(
                conn,
                q_vec,
                top_k=args.top_pages,
                doc_name=rec.doc_name if args.scope == "own_filing" else None,
            )
            pages_by_id[rec.financebench_id] = fetch_pages_text(conn, hits)
    finally:
        conn.close()

    min_sim = args.min_similarity if args.min_similarity is not None else cfg.min_vector_similarity
    timeout_s = args.timeout_seconds or cfg.gemini_timeout_seconds

    for model in models:
        model_state = state.setdefault(model, {})
        client = GeminiAnswerClient(
            cfg.gemini_api_key,
            models=(model,),
            timeout_seconds=timeout_s,
            min_vector_similarity=min_sim,
            allow_fallback=False,
        )
        calls_this_run = 0
        for rec in subset:
            fid = rec.financebench_id
            if fid in model_state and not args.retry_errors:
                continue
            if args.max_calls_per_model is not None and calls_this_run >= args.max_calls_per_model:
                break
            pages = pages_by_id[fid]
            t0 = time.perf_counter()
            try:
                res = client.answer(
                    rec.question,
                    pages,
                    enforce_evidence_gate=not args.disable_evidence_gate,
                )
                scoring = score_answer_correctness(res.answer, rec.answer, refused=res.refused)
                entry = {
                    **res.to_metadata_dict(include_answer_text=False),
                    "financebench_id": fid,
                    "scope": args.scope,
                    "retrieved_pages": [
                        {"doc_name": p.doc_name, "page_num": p.page_num, "score": round(p.score, 4)}
                        for p in pages
                    ],
                    "correctness": scoring,
                }
            except (LLMAPIError, AnswerValidationError) as exc:
                status = exc.status_code if isinstance(exc, LLMAPIError) else None
                is_to = exc.is_timeout if isinstance(exc, LLMAPIError) else False
                entry = {
                    "financebench_id": fid,
                    "scope": args.scope,
                    "model_used": model,
                    "refused": False,
                    "refusal_reason": "",
                    "citation_count": 0,
                    "verified_citation_count": 0,
                    "all_citations_verified": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error_type": type(exc).__name__,
                    "error_status_code": status,
                    "is_timeout": is_to,
                    "correctness": {"correct": False, "method": "error", "score": 0.0},
                }
            model_state[fid] = entry
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            calls_this_run += 1
            print(
                f"[{model}] {fid}: err={entry.get('error_type')} status={entry.get('error_status_code')} "
                f"refused={entry['refused']} correct={entry['correctness']['correct']} "
                f"cit={entry['verified_citation_count']}/{entry['citation_count']} "
                f"ms={entry['latency_ms']:.0f}",
                flush=True,
            )
            if args.delay_seconds > 0:
                time.sleep(args.delay_seconds)

    model_rows = []
    for model in models:
        entries = [state.get(model, {}).get(r.financebench_id) for r in subset]
        present = [e for e in entries if e is not None]
        attempted = len(present)
        succeeded = [e for e in present if not e.get("error_type")]
        answered = [e for e in succeeded if not e.get("refused")]
        latencies = [float(e.get("latency_ms", 0.0)) for e in present]
        err_counts = {"http_429": 0, "http_503": 0, "timeout": 0, "other": 0}
        for e in present:
            if not e.get("error_type"):
                continue
            if e.get("error_status_code") == 429:
                err_counts["http_429"] += 1
            elif e.get("error_status_code") == 503:
                err_counts["http_503"] += 1
            elif e.get("is_timeout"):
                err_counts["timeout"] += 1
            else:
                err_counts["other"] += 1
        correct_count = sum(1 for e in succeeded if e["correctness"]["correct"])
        model_rows.append(
            {
                "model": model,
                "attempted": attempted,
                "succeeded": len(succeeded),
                "answered_count": len(answered),
                "refusal_count": sum(1 for e in succeeded if e.get("refused")),
                "correct_count": correct_count,
                "correct_rate": round((correct_count / attempted) if attempted else 0.0, 4),
                "all_citations_verified_count": sum(
                    1 for e in answered if e.get("all_citations_verified")
                ),
                "mean_latency_ms": round((sum(latencies) / attempted) if attempted else 0.0, 2),
                "errors": err_counts,
            }
        )

    summary = {
        "split": "tune",
        "scope": args.scope,
        "sample_count": len(subset),
        "top_pages": args.top_pages,
        "min_vector_similarity": min_sim,
        "models": model_rows,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.table_output is not None:
        args.table_output.parent.mkdir(parents=True, exist_ok=True)
        args.table_output.write_text(_render_model_comparison_md(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_xbrl(args: argparse.Namespace) -> int:
    """Verify one numeric claim against cached SEC XBRL Company Facts (match/mismatch/not_checkable)."""
    try:
        cfg = Config.from_env(require_db=False)
        client = SECCompanyFactsClient(cfg.sec_user_agent, cfg.data_dir / "sec_cache")
    except ConfigError as exc:
        print(f"Cannot run verify-xbrl: {exc}")
        return 2

    claim = XBRLClaim(
        company=args.company,
        metric=args.metric,
        value=args.value,
        unit=args.unit,
        period_kind=args.period_kind,
        period_start=args.period_start,
        period_end=args.period_end,
        period_year=args.period_year,
    )
    res = verify_claim_live(claim, client, rel_tol=args.rel_tol, refresh=args.refresh)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_edgar_ingest(args: argparse.Namespace) -> int:
    """Download, audit headings, embed, and ingest latest 10-K/10-Q HTML into separate tables."""
    try:
        cfg = Config.from_env(require_db=True)
        sub_client = SECSubmissionsClient(cfg.sec_user_agent, cfg.data_dir / "edgar_cache")
        xbrl_client = SECCompanyFactsClient(cfg.sec_user_agent, cfg.data_dir / "sec_cache")
    except ConfigError as exc:
        print(f"Cannot run edgar-ingest: {exc}")
        return 2

    filings = []
    for comp, ticker in TARGET_EDGAR_COMPANIES:
        cik = xbrl_client.resolve_cik(ticker)
        if not cik:
            raise RuntimeError(f"Could not resolve CIK for {ticker}.")
        found = sub_client.fetch_latest_filings(comp, ticker, cik, forms=("10-K", "10-Q"))
        filings.extend(found)
        print(f"Fetched {len(found)} filing(s) for {ticker} ({cik}).", flush=True)

    embedder = LocalEmbedder(
        cfg.embedding_model,
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    tok = embedder.tokenizer

    conn = connect_postgres(cfg.database_url, ensure_vector_extension=True)
    try:
        init_edgar_schema(conn, embedding_dim=cfg.embedding_dim)
    finally:
        conn.close()

    heading_report: list[dict[str, Any]] = []
    total_chunks = 0
    for filing in filings:
        raw_html = filing.local_path.read_bytes()
        parsed = parse_edgar_html(
            filing.doc_name,
            raw_html,
            max_parse_seconds=args.max_parse_seconds,
        )
        all_chunks = []
        chunk_counts: dict[str, int] = {}
        for sec in parsed.sections:
            sec_chunks = chunk_section_tokens(
                sec,
                tok,
                max_content_tokens=cfg.chunk_content_tokens,
                overlap_tokens=cfg.chunk_overlap_tokens,
                max_model_tokens=cfg.max_model_tokens,
            )
            chunk_counts[sec.section_id] = len(sec_chunks)
            all_chunks.extend(sec_chunks)

        texts = [c.text for c in all_chunks]
        vectors: list[list[float]] = []
        if texts:
            model = embedder._ensure_loaded()
            arr = model.encode(  # type: ignore[attr-defined]
                texts,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = [[float(x) for x in row] for row in arr]

        conn = connect_postgres(cfg.database_url)
        try:
            inserted = upsert_edgar_document_and_chunks(
                conn,
                filing,
                parsed,
                all_chunks,
                vectors,
                expected_dim=cfg.embedding_dim,
            )
            db_bytes = check_storage_under_limit(conn)
        finally:
            conn.close()
        total_chunks += inserted

        heading_report.append(
            {
                "doc_name": filing.doc_name,
                "ticker": filing.ticker,
                "form": filing.form,
                "filing_date": filing.filing_date,
                "report_date": filing.report_date,
                "sha256": filing.sha256,
                "size_bytes": filing.size_bytes,
                "status": parsed.status,
                "error": parsed.error,
                "hidden_chars_removed": parsed.hidden_chars_removed,
                "ignored_hidden_blocks": parsed.ignored_hidden_blocks,
                "flagged_sections": [
                    {"section_id": sid, "rules": list(rules)}
                    for sid, rules in parsed.flagged_sections
                ],
                "section_count": len(parsed.sections),
                "chunk_count": inserted,
                "sections": [
                    {
                        "section_id": s.section_id,
                        "section_heading": s.section_heading,
                        "anchor_id": s.anchor_id,
                        "block_index": s.block_index,
                        "char_count": len(s.text),
                        "chunk_count": chunk_counts.get(s.section_id, 0),
                    }
                    for s in parsed.sections
                ],
            }
        )
        print(
            f"Ingested {filing.doc_name}: status={parsed.status} "
            f"sections={len(parsed.sections)} chunks={inserted} db_mb={db_bytes / (1024 * 1024):.2f}",
            flush=True,
        )

    conn = connect_postgres(cfg.database_url)
    try:
        db_bytes = check_storage_under_limit(conn)
        orig_counts = get_corpus_counts(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM edgar_documents")
            ed_docs = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM edgar_chunks")
            ed_chunks = int(cur.fetchone()[0])
    finally:
        conn.close()

    summary = {
        "status": "ok",
        "edgar_documents": ed_docs,
        "edgar_chunks": ed_chunks,
        "chunks_ingested_this_run": total_chunks,
        "original_corpus_counts": orig_counts,
        "db_size_mb": round(db_bytes / (1024 * 1024), 2),
        "filings": heading_report,
    }
    if args.report_output is not None:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "filings"}, indent=2))
    return 0


def _cmd_edgar_answer(args: argparse.Namespace) -> int:
    """Answer from newer SEC HTML filings using section citations (never page numbers)."""
    try:
        cfg = Config.from_env(require_readonly_db=True, require_gemini=True)
        models = validate_model_order(args.models.split(",")) if args.models else cfg.gemini_models
    except ConfigError as exc:
        print(f"Cannot run edgar-answer: {exc}")
        return 2

    embedder = LocalEmbedder(
        cfg.embedding_model,
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    q_vec = embedder.embed_query(args.question)
    conn = connect_postgres(cfg.database_readonly_url)
    try:
        check_storage_under_limit(conn)
        found = search_edgar_sections(
            conn, q_vec, ticker=args.ticker, form=args.form, top_k=args.top_sections
        )
    finally:
        conn.close()

    sections = [s for s, _ in found]
    top_sim = max((sc for _, sc in found), default=0.0)
    res = answer_edgar_sections(
        args.question,
        sections,
        cfg.gemini_api_key,
        models=models,
        timeout_seconds=args.timeout_seconds or cfg.gemini_timeout_seconds,
        top_similarity=top_sim,
        min_vector_similarity=args.min_similarity
        if args.min_similarity is not None
        else cfg.min_vector_similarity,
    )
    print(json.dumps(res, indent=2))
    return 0


def _extract_item_1a_text(html_path: Path, *, max_parse_seconds: float) -> tuple[str, str, str]:
    raw = html_path.read_bytes()
    doc_name = html_path.stem
    parsed = parse_edgar_html(doc_name, raw, max_parse_seconds=max_parse_seconds)
    if parsed.status != "ok":
        raise ValueError(f"Failed to parse {html_path.name}: {parsed.error}")
    hits = [s for s in parsed.sections if "item_1a" in s.section_id]
    if not hits:
        raise ValueError(f"No Item 1A section found in {html_path.name}.")
    best = max(hits, key=lambda s: len(s.text))
    return doc_name, best.section_id, best.text


def _cmd_risk_diff(args: argparse.Namespace) -> int:
    """Compare Item 1A risk factors between two local EDGAR HTML 10-K files."""
    if not args.prev_html.is_file() or not args.curr_html.is_file():
        print("Both --prev-html and --curr-html must point to existing files.")
        return 2
    if args.prev_html.suffix.lower() not in (
        ".htm",
        ".html",
    ) or args.curr_html.suffix.lower() not in (
        ".htm",
        ".html",
    ):
        print("Both --prev-html and --curr-html must be .htm or .html files.")
        return 2
    if args.max_calls < 0:
        print("--max-calls must be non-negative.")
        return 2

    cfg = Config.from_env(require_db=False, require_gemini=bool(args.run_llm))
    prev_doc, prev_sec_id, prev_text = _extract_item_1a_text(
        args.prev_html, max_parse_seconds=args.max_parse_seconds
    )
    curr_doc, curr_sec_id, curr_text = _extract_item_1a_text(
        args.curr_html, max_parse_seconds=args.max_parse_seconds
    )
    prev_passages = split_risk_passages(prev_text, max_chars=2_400)
    curr_passages = split_risk_passages(curr_text, max_chars=2_400)

    embedder = LocalEmbedder(
        cfg.embedding_model,
        revision=cfg.embedding_revision,
        expected_dim=cfg.embedding_dim,
        max_model_tokens=cfg.max_model_tokens,
    )
    prev_vecs = (
        embedder.embed_texts_windowed([p.text for p in prev_passages]) if prev_passages else []
    )
    curr_vecs = (
        embedder.embed_texts_windowed([p.text for p in curr_passages]) if curr_passages else []
    )
    candidates, local_stats = match_risk_passages_locally(
        prev_passages, curr_passages, prev_vecs, curr_vecs
    )

    summary: dict[str, Any] = {
        "prev_doc": prev_doc,
        "prev_section_id": prev_sec_id,
        "curr_doc": curr_doc,
        "curr_section_id": curr_sec_id,
        "local_stats": local_stats,
        "llm_called": False,
    }

    if args.run_llm:
        total = len(candidates)
        if total > args.max_calls and not args.allow_over_max:
            print(
                f"Refusing to run {total} LLM calls (> --max-calls {args.max_calls}). "
                "Pass --allow-over-max to proceed."
            )
            return 2
        models = validate_model_order(args.models.split(",")) if args.models else cfg.gemini_models
        labels: dict[str, int] = {}
        review_items: list[dict[str, Any]] = []
        last_ts = 0.0
        for idx, cand in enumerate(candidates):
            if args.min_interval_seconds > 0 and last_ts > 0.0:
                gap = args.min_interval_seconds - (time.monotonic() - last_ts)
                if gap > 0.0:
                    time.sleep(gap)
            last_ts = time.monotonic()
            res = classify_risk_candidate_llm(
                cand,
                prev_text,
                curr_text,
                cfg.gemini_api_key,
                prev_passages=prev_passages,
                curr_passages=curr_passages,
                models=models,
                allow_fallback=not args.no_fallback,
            )
            fl = str(res["final_label"])
            labels[fl] = labels.get(fl, 0) + 1
            if args.review_output is not None:
                review_items.append(
                    {
                        "index": idx,
                        "candidate_kind": cand.kind,
                        "original_label": res["original_label"],
                        "final_label": fl,
                        "downgrade_reason": res["downgrade_reason"],
                        "prev_quote_verified": res["prev_quote_verified"],
                        "curr_quote_verified": res["curr_quote_verified"],
                        "summary": res["summary"],
                        "prev_quote": res["prev_quote"],
                        "curr_quote": res["curr_quote"],
                        "prev_passage": cand.prev_passage.text if cand.prev_passage else None,
                        "curr_passage": cand.curr_passage.text if cand.curr_passage else None,
                    }
                )
        summary["llm_called"] = True
        summary["models"] = list(models)
        summary["allow_fallback"] = not args.no_fallback
        summary["final_labels"] = dict(sorted(labels.items()))
        if args.review_output is not None:
            args.review_output.parent.mkdir(parents=True, exist_ok=True)
            args.review_output.write_text(
                json.dumps(
                    {
                        "prev_doc": prev_doc,
                        "curr_doc": curr_doc,
                        "items": review_items,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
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

    ans = sub.add_parser("answer", help="Answer one question with verified page citations.")
    ans.add_argument("--question", required=True)
    ans.add_argument("--doc-name", default=None)
    ans.add_argument("--top-pages", type=int, default=DEFAULT_ANSWER_TOP_PAGES)
    ans.add_argument("--models", default=None, help="Comma-separated Gemini model order.")
    ans.add_argument("--timeout-seconds", type=int, default=None)
    ans.add_argument("--min-similarity", type=float, default=None)
    ans.add_argument("--no-fallback", action="store_true")
    ans.add_argument(
        "--no-question-filter",
        action="store_true",
        help="Disable automatic question-only company/year filing filter.",
    )
    ans.add_argument(
        "--no-hyde",
        action="store_true",
        help="Disable HyDE expansion and financial-statement boost.",
    )
    ans.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable Stage-2 listwise Gemini reranker (and RRF Stage-1 pool).",
    )
    ans.add_argument(
        "--no-xbrl",
        action="store_true",
        help="Skip SEC XBRL verification on numeric claims.",
    )
    ans.set_defaults(func=_cmd_answer)

    cm = sub.add_parser("compare-models", help="Compare Gemini models on tuning questions only.")
    cm.add_argument("--split", choices=("tune", "test"), default="tune")
    cm.add_argument("--scope", choices=("all", "own_filing"), default="all")
    cm.add_argument("--models", default=None, help="Comma-separated Gemini model list.")
    cm.add_argument("--sample-ids", type=Path, default=None)
    cm.add_argument("--max-questions", type=int, default=None)
    cm.add_argument("--max-calls-per-model", type=int, default=None)
    cm.add_argument("--top-pages", type=int, default=DEFAULT_ANSWER_TOP_PAGES)
    cm.add_argument("--delay-seconds", type=float, default=13.0)
    cm.add_argument("--timeout-seconds", type=int, default=None)
    cm.add_argument("--min-similarity", type=float, default=None)
    cm.add_argument("--disable-evidence-gate", action="store_true")
    cm.add_argument("--retry-errors", action="store_true")
    cm.add_argument("--checkpoint", type=Path, default=Path("results/model_compare_ckpt.json"))
    cm.add_argument("--output", type=Path, default=Path("results/model_comparison.json"))
    cm.add_argument("--table-output", type=Path, default=Path("results/model_comparison.md"))
    cm.set_defaults(func=_cmd_compare_models)

    xb = sub.add_parser("verify-xbrl", help="Check a numeric claim against SEC XBRL company facts.")
    xb.add_argument("--company", required=True)
    xb.add_argument("--metric", required=True)
    xb.add_argument("--value", type=float, required=True)
    xb.add_argument("--unit", required=True)
    xb.add_argument("--period-kind", choices=("annual", "quarterly", "instant"), required=True)
    xb.add_argument("--period-start", default=None)
    xb.add_argument("--period-end", default=None)
    xb.add_argument("--period-year", type=int, default=None)
    xb.add_argument("--rel-tol", type=float, default=0.01)
    xb.add_argument("--refresh", action="store_true")
    xb.set_defaults(func=_cmd_verify_xbrl)

    ei = sub.add_parser("edgar-ingest", help="Fetch and ingest latest MSFT/AMD/NKE 10-K/10-Q HTML.")
    ei.add_argument("--batch-size", type=int, default=16)
    ei.add_argument("--max-parse-seconds", type=float, default=MAX_HTML_PARSE_SECONDS)
    ei.add_argument("--report-output", type=Path, default=Path("results/edgar_ingest_report.json"))
    ei.set_defaults(func=_cmd_edgar_ingest)

    ea = sub.add_parser("edgar-answer", help="Answer from EDGAR HTML filings citing sections.")
    ea.add_argument("--question", required=True)
    ea.add_argument("--ticker", default=None)
    ea.add_argument("--form", choices=("10-K", "10-Q"), default=None)
    ea.add_argument("--top-sections", type=int, default=4)
    ea.add_argument("--models", default=None)
    ea.add_argument("--timeout-seconds", type=int, default=None)
    ea.add_argument("--min-similarity", type=float, default=None)
    ea.set_defaults(func=_cmd_edgar_answer)

    rd = sub.add_parser(
        "risk-diff",
        help="Compare Item 1A risk factors between two local EDGAR HTML 10-K files.",
    )
    rd.add_argument("--prev-html", type=Path, required=True)
    rd.add_argument("--curr-html", type=Path, required=True)
    rd.add_argument("--max-parse-seconds", type=float, default=MAX_HTML_PARSE_SECONDS)
    rd.add_argument(
        "--run-llm", action="store_true", help="Classify flagged candidates via Gemini."
    )
    rd.add_argument("--max-calls", type=int, default=50)
    rd.add_argument("--allow-over-max", action="store_true")
    rd.add_argument("--models", default=None)
    rd.add_argument("--no-fallback", action="store_true")
    rd.add_argument("--min-interval-seconds", type=float, default=4.5)
    rd.add_argument("--output", type=Path, default=None)
    rd.add_argument("--review-output", type=Path, default=None)
    rd.set_defaults(func=_cmd_risk_diff)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
