"""Three page-level retrievers: keyword OR baseline, exact vector, and hybrid RRF (k=60).

Supports both across-all-filings search (default) and optional own-filing restriction
via a parameterized `doc_name` filter. All SQL is strictly parameterized.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from filing_rag.config import DEFAULT_CANDIDATE_PAGES, DEFAULT_RRF_K, MAX_QUERY_CHARS
from filing_rag.text_safety import strip_hidden_chars


@dataclass(frozen=True)
class PageHit:
    """Single ranked document page result (1-based page_num)."""

    doc_name: str
    page_num: int
    score: float
    rank: int


def validate_query_text(query: str, *, max_chars: int = MAX_QUERY_CHARS) -> str:
    """Reject empty, NUL-containing, or oversized queries and strip hidden Unicode chars."""
    if not isinstance(query, str):
        raise ValueError("Query must be a string.")
    if "\x00" in query:
        raise ValueError("Query must not contain NUL bytes.")
    if len(query.strip()) > max_chars:
        raise ValueError(f"Query exceeds maximum length ({len(query.strip())} > {max_chars}).")
    cleaned, _ = strip_hidden_chars(query)
    cleaned = cleaned.strip()
    if not cleaned:
        raise ValueError("Query must not be empty.")
    if len(cleaned) > max_chars:
        raise ValueError(f"Query exceeds maximum length ({len(cleaned)} > {max_chars}).")
    return cleaned


def _validate_optional_doc_name(doc_name: str | None) -> str | None:
    if doc_name is None:
        return None
    if not isinstance(doc_name, str) or not doc_name.strip():
        raise ValueError("doc_name filter must be a non-empty string.")
    if "\x00" in doc_name:
        raise ValueError("doc_name filter must not contain NUL bytes.")
    return doc_name.strip()


KEYWORD_OR_SQL = """
WITH q AS (
    SELECT string_agg(quote_literal(u.lexeme), ' | ') AS qtext
    FROM unnest(to_tsvector('english', %(query)s)) AS u
),
parsed AS (
    SELECT CASE
        WHEN q.qtext IS NOT NULL AND q.qtext <> '' THEN q.qtext::tsquery
        ELSE NULL
    END AS tsq
    FROM q
),
scored AS (
    SELECT
        c.doc_name,
        c.page_num,
        MAX(ts_rank(c.tsv, p.tsq, 32)) AS score
    FROM chunks c
    CROSS JOIN parsed p
    WHERE p.tsq IS NOT NULL
      AND c.tsv @@ p.tsq
    GROUP BY c.doc_name, c.page_num
)
SELECT doc_name, page_num, score
FROM scored
ORDER BY score DESC, doc_name ASC, page_num ASC
LIMIT %(limit)s
"""

KEYWORD_OR_DOC_SQL = """
WITH q AS (
    SELECT string_agg(quote_literal(u.lexeme), ' | ') AS qtext
    FROM unnest(to_tsvector('english', %(query)s)) AS u
),
parsed AS (
    SELECT CASE
        WHEN q.qtext IS NOT NULL AND q.qtext <> '' THEN q.qtext::tsquery
        ELSE NULL
    END AS tsq
    FROM q
),
scored AS (
    SELECT
        c.doc_name,
        c.page_num,
        MAX(ts_rank(c.tsv, p.tsq, 32)) AS score
    FROM chunks c
    CROSS JOIN parsed p
    WHERE p.tsq IS NOT NULL
      AND c.doc_name = %(doc_name)s
      AND c.tsv @@ p.tsq
    GROUP BY c.doc_name, c.page_num
)
SELECT doc_name, page_num, score
FROM scored
ORDER BY score DESC, doc_name ASC, page_num ASC
LIMIT %(limit)s
"""

EXACT_VECTOR_SQL = """
SELECT
    doc_name,
    page_num,
    MIN(embedding <=> %(embedding)s) AS dist
FROM chunks
GROUP BY doc_name, page_num
ORDER BY dist ASC, doc_name ASC, page_num ASC
LIMIT %(limit)s
"""

EXACT_VECTOR_DOC_SQL = """
SELECT
    doc_name,
    page_num,
    MIN(embedding <=> %(embedding)s) AS dist
FROM chunks
WHERE doc_name = %(doc_name)s
GROUP BY doc_name, page_num
ORDER BY dist ASC, doc_name ASC, page_num ASC
LIMIT %(limit)s
"""


def keyword_search_pages(
    conn: Any,
    query: str,
    *,
    top_k: int = 10,
    doc_name: str | None = None,
) -> list[PageHit]:
    """Safely parameterized OR full-text baseline ranked by length-normalized ts_rank."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    safe_query = validate_query_text(query)
    safe_doc = _validate_optional_doc_name(doc_name)
    if safe_doc is None:
        sql = KEYWORD_OR_SQL
        params: dict[str, Any] = {"query": safe_query, "limit": int(top_k)}
    else:
        sql = KEYWORD_OR_DOC_SQL
        params = {"query": safe_query, "doc_name": safe_doc, "limit": int(top_k)}
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        PageHit(doc_name=str(doc), page_num=int(pg), score=float(score), rank=idx)
        for idx, (doc, pg, score) in enumerate(rows, start=1)
    ]


def vector_search_pages(
    conn: Any,
    query_embedding: Sequence[float],
    *,
    top_k: int = 10,
    doc_name: str | None = None,
) -> list[PageHit]:
    """Exact cosine vector search over pgvector (no HNSW index)."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not query_embedding:
        raise ValueError("query_embedding must not be empty.")
    safe_doc = _validate_optional_doc_name(doc_name)
    from pgvector import Vector

    if safe_doc is None:
        sql = EXACT_VECTOR_SQL
        params: dict[str, Any] = {"embedding": Vector(query_embedding), "limit": int(top_k)}
    else:
        sql = EXACT_VECTOR_DOC_SQL
        params = {
            "embedding": Vector(query_embedding),
            "doc_name": safe_doc,
            "limit": int(top_k),
        }
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        PageHit(doc_name=str(doc), page_num=int(pg), score=1.0 - float(dist), rank=idx)
        for idx, (doc, pg, dist) in enumerate(rows, start=1)
    ]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[PageHit]],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = 10,
) -> list[PageHit]:
    """Fuse multiple page-level ranked lists via RRF: sum(1 / (k + rank)).

    Deduplicates duplicate (doc_name, page_num) entries within each list (keeps best rank).
    Tie-breaks deterministically by best individual rank, doc_name, page_num.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    scores: dict[tuple[str, int], float] = {}
    best_rank: dict[tuple[str, int], int] = {}

    for hits in ranked_lists:
        seen_in_list: set[tuple[str, int]] = set()
        effective_rank = 0
        for hit in hits:
            key = (hit.doc_name, hit.page_num)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            effective_rank += 1
            scores[key] = scores.get(key, 0.0) + (1.0 / (k + effective_rank))
            if key not in best_rank or effective_rank < best_rank[key]:
                best_rank[key] = effective_rank

    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0][0], item[0][1]),
    )[:top_k]
    return [
        PageHit(doc_name=key[0], page_num=key[1], score=score, rank=idx)
        for idx, (key, score) in enumerate(ordered, start=1)
    ]


def hybrid_rrf_search_pages(
    conn: Any,
    query: str,
    query_embedding: Sequence[float],
    *,
    k: int = DEFAULT_RRF_K,
    candidate_pages: int = DEFAULT_CANDIDATE_PAGES,
    top_k: int = 10,
    doc_name: str | None = None,
) -> list[PageHit]:
    """Hybrid search combining OR keyword baseline + exact vector search via RRF (k=60)."""
    kw_hits = keyword_search_pages(conn, query, top_k=candidate_pages, doc_name=doc_name)
    vec_hits = vector_search_pages(conn, query_embedding, top_k=candidate_pages, doc_name=doc_name)
    return reciprocal_rank_fusion([kw_hits, vec_hits], k=k, top_k=top_k)
