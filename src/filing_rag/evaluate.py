"""Page-level retrieval evaluation metrics (recall@5, MRR@10, doc@k, page@k) and table output."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from filing_rag.dataset import QuestionRecord
from filing_rag.retrievers import PageHit

RetrieverFn = Callable[[str, int], list[PageHit]]
ScopedRetrieverFn = Callable[[QuestionRecord, int], list[PageHit]]


def _dedupe_pages(hits: Sequence[PageHit]) -> list[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    out: list[tuple[str, int]] = []
    for h in hits:
        key = (h.doc_name, h.page_num)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def recall_at_k(
    hits: Sequence[PageHit],
    gold_pages: frozenset[tuple[str, int]],
    *,
    k: int = 5,
) -> float:
    """Fraction of unique gold (doc_name, page_num_1based) pages retrieved in top k."""
    if not gold_pages or k <= 0:
        return 0.0
    top_k = set(_dedupe_pages(hits)[:k])
    return len(top_k & gold_pages) / len(gold_pages)


def mrr_at_k(
    hits: Sequence[PageHit],
    gold_pages: frozenset[tuple[str, int]],
    *,
    k: int = 10,
) -> float:
    """Reciprocal rank of the first gold page found in top k (0.0 if absent)."""
    if not gold_pages or k <= 0:
        return 0.0
    for rank, page_key in enumerate(_dedupe_pages(hits)[:k], start=1):
        if page_key in gold_pages:
            return 1.0 / rank
    return 0.0


def doc_hit_at_k(
    hits: Sequence[PageHit],
    gold_pages: frozenset[tuple[str, int]],
    *,
    k: int = 5,
) -> bool:
    """True if at least one gold doc_name appears in the top k deduplicated page hits."""
    if not gold_pages or k <= 0:
        return False
    gold_docs = {doc for doc, _ in gold_pages}
    return any(doc in gold_docs for doc, _ in _dedupe_pages(hits)[:k])


def page_hit_at_k(
    hits: Sequence[PageHit],
    gold_pages: frozenset[tuple[str, int]],
    *,
    k: int = 5,
) -> bool:
    """True if at least one exact gold (doc_name, page_num) appears in the top k hits."""
    if not gold_pages or k <= 0:
        return False
    return bool(set(_dedupe_pages(hits)[:k]) & gold_pages)


@dataclass(frozen=True)
class RetrieverEvalSummary:
    name: str
    split: str
    question_count: int
    recall_at_5: float
    mrr_at_10: float
    mean_latency_ms: float
    total_ms: float
    error_count: int
    scope: str = "all"
    doc_hit_at_5: int = 0
    page_hit_at_5: int = 0
    doc_hit_at_10: int = 0
    page_hit_at_10: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "retriever": self.name,
            "split": self.split,
            "scope": self.scope,
            "question_count": self.question_count,
            "recall_at_5": round(self.recall_at_5, 4),
            "mrr_at_10": round(self.mrr_at_10, 4),
            "doc_hit_at_5": self.doc_hit_at_5,
            "page_hit_at_5": self.page_hit_at_5,
            "doc_hit_at_10": self.doc_hit_at_10,
            "page_hit_at_10": self.page_hit_at_10,
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "error_count": self.error_count,
        }


def evaluate_retriever_detailed(
    name: str,
    split: str,
    records: Sequence[QuestionRecord],
    retriever: ScopedRetrieverFn,
    *,
    scope: str = "all",
    top_k: int = 10,
) -> tuple[RetrieverEvalSummary, list[dict[str, Any]]]:
    """Evaluate one retriever and return (summary, per_question_ranks).

    Per-question entries store ONLY IDs, doc_names, 1-based page numbers, ranks, and scores.
    No question text, evidence text, or chunk content is stored.
    """
    recalls: list[float] = []
    mrrs: list[float] = []
    doc5 = 0
    page5 = 0
    doc10 = 0
    page10 = 0
    errors = 0
    per_question: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for rec in records:
        gold_sorted = [{"doc_name": doc, "page_num": pg} for doc, pg in sorted(rec.gold_pages)]
        try:
            hits = retriever(rec, top_k)
        except Exception as exc:
            errors += 1
            recalls.append(0.0)
            mrrs.append(0.0)
            per_question.append(
                {
                    "financebench_id": rec.financebench_id,
                    "doc_name": rec.doc_name,
                    "gold_pages": gold_sorted,
                    "recall_at_5": 0.0,
                    "mrr_at_10": 0.0,
                    "doc_hit_at_5": False,
                    "page_hit_at_5": False,
                    "doc_hit_at_10": False,
                    "page_hit_at_10": False,
                    "error_type": type(exc).__name__,
                    "hits": [],
                }
            )
            continue

        r5 = recall_at_k(hits, rec.gold_pages, k=5)
        m10 = mrr_at_k(hits, rec.gold_pages, k=10)
        d5 = doc_hit_at_k(hits, rec.gold_pages, k=5)
        p5 = page_hit_at_k(hits, rec.gold_pages, k=5)
        d10 = doc_hit_at_k(hits, rec.gold_pages, k=10)
        p10 = page_hit_at_k(hits, rec.gold_pages, k=10)
        recalls.append(r5)
        mrrs.append(m10)
        doc5 += int(d5)
        page5 += int(p5)
        doc10 += int(d10)
        page10 += int(p10)
        per_question.append(
            {
                "financebench_id": rec.financebench_id,
                "doc_name": rec.doc_name,
                "gold_pages": gold_sorted,
                "recall_at_5": round(r5, 4),
                "mrr_at_10": round(m10, 4),
                "doc_hit_at_5": d5,
                "page_hit_at_5": p5,
                "doc_hit_at_10": d10,
                "page_hit_at_10": p10,
                "error_type": None,
                "hits": [
                    {
                        "rank": idx,
                        "doc_name": h.doc_name,
                        "page_num": h.page_num,
                        "score": round(h.score, 6),
                    }
                    for idx, h in enumerate(hits[:top_k], start=1)
                ],
            }
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    n = len(records)
    summary = RetrieverEvalSummary(
        name=name,
        split=split,
        question_count=n,
        recall_at_5=(sum(recalls) / n) if n else 0.0,
        mrr_at_10=(sum(mrrs) / n) if n else 0.0,
        mean_latency_ms=(total_ms / n) if n else 0.0,
        total_ms=total_ms,
        error_count=errors,
        scope=scope,
        doc_hit_at_5=doc5,
        page_hit_at_5=page5,
        doc_hit_at_10=doc10,
        page_hit_at_10=page10,
    )
    return summary, per_question


def evaluate_retriever(
    name: str,
    split: str,
    records: Sequence[QuestionRecord],
    retriever: RetrieverFn,
    *,
    scope: str = "all",
    top_k: int = 10,
) -> RetrieverEvalSummary:
    """Evaluate one retriever over a split without storing question or evidence text."""
    summary, _ = evaluate_retriever_detailed(
        name,
        split,
        records,
        lambda rec, k: retriever(rec.question, k),
        scope=scope,
        top_k=top_k,
    )
    return summary


def _fmt_hit_count(row: dict[str, Any], key: str, total: int) -> str:
    if key not in row or row[key] is None:
        return "—"
    return f"{int(row[key])}/{total}"


def render_results_table_md(reports: Sequence[dict[str, Any]]) -> str:
    """Render a Markdown summary table from evaluation report dicts (no dataset text)."""
    lines = [
        "# Retrieval Evaluation Results",
        "",
        "Contains aggregate scores only (no question text, evidence text, or chunk content).",
        "",
    ]
    for report in reports:
        split = str(report.get("split", "unknown"))
        scope = str(report.get("scope", "all"))
        q_count = int(report.get("question_count", 0))
        scope_label = "own filing only" if scope == "own_filing" else "across all filings"
        note = " (frozen baseline copied from existing JSON)" if report.get("frozen_copy") else ""
        lines.append(f"## `{split}` split — {scope_label} (`{q_count}` questions){note}")
        lines.append("")
        lines.append(
            "| Retriever | `recall@5` | `MRR@10` | `doc@5` | `page@5` | `doc@10` | `page@10` | Mean Latency | Errors |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in report.get("results", []):
            total = int(row.get("question_count", q_count))
            lines.append(
                f"| `{row['retriever']}` "
                f"| `{row['recall_at_5']:.4f}` "
                f"| `{row['mrr_at_10']:.4f}` "
                f"| `{_fmt_hit_count(row, 'doc_hit_at_5', total)}` "
                f"| `{_fmt_hit_count(row, 'page_hit_at_5', total)}` "
                f"| `{_fmt_hit_count(row, 'doc_hit_at_10', total)}` "
                f"| `{_fmt_hit_count(row, 'page_hit_at_10', total)}` "
                f"| `{row['mean_latency_ms']:.2f} ms` "
                f"| `{int(row['error_count'])}` |"
            )
        lines.append("")
    return "\n".join(lines)
