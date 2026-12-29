"""Page-level retrieval evaluation metrics (recall@5, MRR@10) with split isolation."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from filing_rag.dataset import QuestionRecord
from filing_rag.retrievers import PageHit

RetrieverFn = Callable[[str, int], list[PageHit]]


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "retriever": self.name,
            "split": self.split,
            "question_count": self.question_count,
            "recall_at_5": round(self.recall_at_5, 4),
            "mrr_at_10": round(self.mrr_at_10, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "error_count": self.error_count,
        }


def evaluate_retriever(
    name: str,
    split: str,
    records: Sequence[QuestionRecord],
    retriever: RetrieverFn,
    *,
    top_k: int = 10,
) -> RetrieverEvalSummary:
    """Evaluate one retriever over a split without storing question or evidence text."""
    recalls: list[float] = []
    mrrs: list[float] = []
    errors = 0
    t0 = time.perf_counter()

    for rec in records:
        try:
            hits = retriever(rec.question, top_k)
        except Exception:
            errors += 1
            recalls.append(0.0)
            mrrs.append(0.0)
            continue
        recalls.append(recall_at_k(hits, rec.gold_pages, k=5))
        mrrs.append(mrr_at_k(hits, rec.gold_pages, k=10))

    total_ms = (time.perf_counter() - t0) * 1000.0
    n = len(records)
    return RetrieverEvalSummary(
        name=name,
        split=split,
        question_count=n,
        recall_at_5=(sum(recalls) / n) if n else 0.0,
        mrr_at_10=(sum(mrrs) / n) if n else 0.0,
        mean_latency_ms=(total_ms / n) if n else 0.0,
        total_ms=total_ms,
        error_count=errors,
    )
