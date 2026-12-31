"""Retrieval ablations (stdlib only): BM25Okapi, question-only filing filter, weighted RRF, p95."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from filing_rag.config import DEFAULT_CANDIDATE_PAGES, DEFAULT_RRF_K
from filing_rag.retrievers import (
    PageHit,
    hybrid_rrf_search_pages,
    keyword_search_pages,
    reciprocal_rank_fusion,
    validate_query_text,
    vector_search_pages,
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"\b(?:fy\s*)?(20[12]\d)\b", re.IGNORECASE)
_QUARTER_RE = re.compile(r"\bq([1-4])\b", re.IGNORECASE)
_FORM_RE = re.compile(r"\b(10[-\s]?k|10[-\s]?q|8[-\s]?k)\b", re.IGNORECASE)
_DOC_META_RE = re.compile(
    r"^(?P<slug>[A-Za-z0-9]+?)_(?P<year>20[12]\d)(?P<quarter>Q[1-4])?(?:_(?P<rest>.+))?$",
    re.IGNORECASE,
)

# Normalized slug -> (case_insensitive_phrases, case_sensitive_aliases).
# Avoid bare ordinary words ("block", "square", "ko", "aes") that cause false matches.
_COMPANY_ALIASES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "3m": (("3m",), ("MMM",)),
    "activisionblizzard": (("activision blizzard", "activision"), ()),
    "adobe": (("adobe",), ()),
    "aes": (("aes corporation", "aes corp"), ("AES",)),
    "amazon": (("amazon",), ("AMZN",)),
    "amcor": (("amcor",), ()),
    "amd": (("advanced micro devices", "amd"), ("AMD",)),
    "americanexpress": (("american express", "amex"), ("AXP",)),
    "americanwaterworks": (("american water works", "american water"), ("AWK",)),
    "bestbuy": (("best buy", "bestbuy"), ("BBY",)),
    "block": (
        ("block inc", "block, inc", "square inc", "square, inc"),
        (
            "Block's",
            "Square's",
            "for Block",
            "at Block",
            "of Block",
            "in Block",
            "for Square",
            "at Square",
            "of Square",
            "in Square",
        ),
    ),
    "boeing": (("boeing",), ("BA",)),
    "cocacola": (("coca-cola", "coca cola"), ()),
    "corning": (("corning",), ("GLW",)),
    "costco": (("costco",), ("COST",)),
    "cvshealth": (("cvs health", "cvs"), ("CVS",)),
    "footlocker": (("foot locker", "footlocker"), ("FL",)),
    "generalmills": (("general mills",), ("GIS",)),
    "johnsonjohnson": (("johnson & johnson", "johnson and johnson", "j&j"), ("JNJ",)),
    "jpmorgan": (
        ("jpmorgan chase", "jp morgan chase", "j.p. morgan", "jpmorgan", "jp morgan"),
        ("JPM",),
    ),
    "kraftheinz": (("kraft heinz", "kraft"), ("KHC",)),
    "lockheedmartin": (("lockheed martin", "lockheed"), ("LMT",)),
    "mgmresorts": (("mgm resorts",), ("MGM",)),
    "microsoft": (("microsoft",), ("MSFT",)),
    "netflix": (("netflix",), ("NFLX",)),
    "nike": (("nike",), ("NKE",)),
    "paypal": (("paypal",), ("PYPL",)),
    "pepsico": (("pepsico", "pepsi"), ("PEP",)),
    "pfizer": (("pfizer",), ("PFE",)),
    "ultabeauty": (("ulta beauty", "ulta"), ("ULTA",)),
    "verizon": (("verizon",), ("VZ",)),
    "walmart": (("walmart", "wal-mart"), ("WMT",)),
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _tokenize_bm25(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25PageIndex:
    """In-memory Okapi BM25 page index built from extracted chunk text (zero schema changes)."""

    def __init__(
        self,
        pages: Sequence[tuple[str, int, str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._keys: list[tuple[str, int]] = []
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for idx, (doc_name, page_num, text) in enumerate(pages):
            toks = _tokenize_bm25(text)
            self._keys.append((doc_name, int(page_num)))
            self._doc_len.append(len(toks))
            counts = Counter(toks)
            for term, tf in counts.items():
                self._postings[term].append((idx, tf))

        self._n_docs = len(self._keys)
        total_len = sum(self._doc_len)
        self._avgdl = (total_len / self._n_docs) if self._n_docs else 1.0

    @property
    def page_count(self) -> int:
        return self._n_docs

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        doc_names: frozenset[str] | None = None,
    ) -> list[PageHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        safe_q = validate_query_text(query)
        terms = list(dict.fromkeys(_tokenize_bm25(safe_q)))
        if not terms or self._n_docs == 0:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            posting = self._postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1.0 + ((self._n_docs - df + 0.5) / (df + 0.5)))
            for doc_idx, tf in posting:
                if doc_names is not None and self._keys[doc_idx][0] not in doc_names:
                    continue
                dl = self._doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ordered = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._keys[item[0]][0], self._keys[item[0]][1]),
        )[:top_k]
        return [
            PageHit(
                doc_name=self._keys[idx][0],
                page_num=self._keys[idx][1],
                score=score,
                rank=rank,
            )
            for rank, (idx, score) in enumerate(ordered, start=1)
        ]


@dataclass(frozen=True)
class FilingMetadata:
    doc_name: str
    slug: str
    year: str | None
    quarter: str | None
    form: str | None


def parse_doc_metadata(doc_name: str) -> FilingMetadata:
    m = _DOC_META_RE.match(doc_name)
    if not m:
        return FilingMetadata(
            doc_name=doc_name, slug=doc_name.lower(), year=None, quarter=None, form=None
        )
    slug = m.group("slug").lower()
    year = m.group("year")
    quarter = m.group("quarter").lower() if m.group("quarter") else None
    rest = (m.group("rest") or "").lower()
    form: str | None = None
    if "10k" in rest:
        form = "10k"
    elif "10q" in rest:
        form = "10q"
    elif "8k" in rest:
        form = "8k"
    return FilingMetadata(doc_name=doc_name, slug=slug, year=year, quarter=quarter, form=form)


def _phrase_in_question(phrase: str, text: str, *, case_sensitive: bool = False) -> bool:
    pat = r"(?<![A-Za-z0-9])" + re.escape(phrase) + r"(?![A-Za-z0-9])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return bool(re.search(pat, text, flags=flags))


def infer_target_docs_from_question(
    question: str,
    indexed_doc_names: Sequence[str],
) -> tuple[frozenset[str] | None, dict[str, Any]]:
    """Infer candidate filings strictly from question text (never from dataset metadata).

    Returns (None, metadata) to fall back to all filings whenever no company matches,
    multiple companies match ambiguously, or a requested year is not indexed.
    """
    q_raw = validate_query_text(question)
    q_low = q_raw.lower()
    metas = [parse_doc_metadata(d) for d in indexed_doc_names]
    by_slug: dict[str, list[FilingMetadata]] = defaultdict(list)
    for meta in metas:
        by_slug[meta.slug].append(meta)

    matched_slugs: set[str] = set()
    alias_entries: list[tuple[str, str, bool]] = []
    for slug in by_slug:
        if slug in _COMPANY_ALIASES:
            ci_aliases, cs_aliases = _COMPANY_ALIASES[slug]
        else:
            ci_aliases, cs_aliases = ((slug,), ()) if len(slug) >= 4 else ((), (slug.upper(),))
        for alias in ci_aliases:
            alias_entries.append((alias, slug, False))
        for alias in cs_aliases:
            alias_entries.append((alias, slug, True))
    alias_entries.sort(key=lambda item: -len(item[0]))

    for alias, slug, is_cs in alias_entries:
        if _phrase_in_question(alias, q_raw if is_cs else q_low, case_sensitive=is_cs):
            matched_slugs.add(slug)

    if not matched_slugs:
        return None, {
            "matched_slugs": [],
            "years": [],
            "quarters": [],
            "forms": [],
            "fallback_all": True,
            "fallback_reason": "no_company_match",
        }

    if len(matched_slugs) > 1:
        return None, {
            "matched_slugs": sorted(matched_slugs),
            "years": [],
            "quarters": [],
            "forms": [],
            "fallback_all": True,
            "fallback_reason": "multiple_companies_ambiguous",
        }

    years = sorted(set(_YEAR_RE.findall(q_low)))
    quarters = sorted({f"q{q}" for q in _QUARTER_RE.findall(q_low)})
    forms = sorted({re.sub(r"[-\s]+", "", f.lower()) for f in _FORM_RE.findall(q_low)})

    narrowed = [m for slug in matched_slugs for m in by_slug[slug]]
    if years:
        y_hit = [m for m in narrowed if m.year in years]
        if not y_hit:
            return None, {
                "matched_slugs": sorted(matched_slugs),
                "years": years,
                "quarters": quarters,
                "forms": forms,
                "fallback_all": True,
                "fallback_reason": "requested_year_not_indexed",
            }
        narrowed = y_hit
    if quarters:
        q_hit = [m for m in narrowed if m.quarter in quarters]
        if q_hit:
            narrowed = q_hit
    if forms:
        f_hit = [m for m in narrowed if m.form in forms]
        if f_hit:
            narrowed = f_hit

    return (
        frozenset(m.doc_name for m in narrowed),
        {
            "matched_slugs": sorted(matched_slugs),
            "years": years,
            "quarters": quarters,
            "forms": forms,
            "fallback_all": False,
            "fallback_reason": "",
        },
    )


def weighted_reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[PageHit]],
    weights: Sequence[float],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = 10,
) -> list[PageHit]:
    """Fuse ranked page lists via weighted RRF: sum(weight_i / (k + rank_i))."""
    if len(ranked_lists) != len(weights):
        raise ValueError("ranked_lists and weights lengths must match.")
    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must be positive.")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative.")

    scores: dict[tuple[str, int], float] = {}
    best_rank: dict[tuple[str, int], int] = {}
    for hits, weight in zip(ranked_lists, weights, strict=True):
        if weight == 0:
            continue
        seen: set[tuple[str, int]] = set()
        effective_rank = 0
        for hit in hits:
            key = (hit.doc_name, hit.page_num)
            if key in seen:
                continue
            seen.add(key)
            effective_rank += 1
            scores[key] = scores.get(key, 0.0) + (float(weight) / (k + effective_rank))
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


def percentile_ms(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile over latency measurements in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


KEYWORD_OR_DOCS_SQL = """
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
      AND c.doc_name = ANY(%(doc_names)s)
      AND c.tsv @@ p.tsq
    GROUP BY c.doc_name, c.page_num
)
SELECT doc_name, page_num, score
FROM scored
ORDER BY score DESC, doc_name ASC, page_num ASC
LIMIT %(limit)s
"""

EXACT_VECTOR_DOCS_SQL = """
SELECT
    doc_name,
    page_num,
    MIN(embedding <=> %(embedding)s) AS dist
FROM chunks
WHERE doc_name = ANY(%(doc_names)s)
GROUP BY doc_name, page_num
ORDER BY dist ASC, doc_name ASC, page_num ASC
LIMIT %(limit)s
"""


def keyword_search_pages_in_docs(
    conn: Any,
    query: str,
    doc_names: frozenset[str],
    *,
    top_k: int = 10,
) -> list[PageHit]:
    if top_k <= 0 or not doc_names:
        return []
    safe_query = validate_query_text(query)
    with conn.cursor() as cur:
        cur.execute(
            KEYWORD_OR_DOCS_SQL,
            {"query": safe_query, "doc_names": sorted(doc_names), "limit": int(top_k)},
        )
        rows = cur.fetchall()
    return [
        PageHit(doc_name=str(doc), page_num=int(pg), score=float(score), rank=idx)
        for idx, (doc, pg, score) in enumerate(rows, start=1)
    ]


def vector_search_pages_in_docs(
    conn: Any,
    query_embedding: Sequence[float],
    doc_names: frozenset[str],
    *,
    top_k: int = 10,
) -> list[PageHit]:
    if top_k <= 0 or not doc_names:
        return []
    from pgvector import Vector

    with conn.cursor() as cur:
        cur.execute(
            EXACT_VECTOR_DOCS_SQL,
            {
                "embedding": Vector(query_embedding),
                "doc_names": sorted(doc_names),
                "limit": int(top_k),
            },
        )
        rows = cur.fetchall()
    return [
        PageHit(doc_name=str(doc), page_num=int(pg), score=1.0 - float(dist), rank=idx)
        for idx, (doc, pg, dist) in enumerate(rows, start=1)
    ]


def qfilter_search_pages(
    conn: Any,
    method: str,
    query: str,
    query_embedding: Sequence[float],
    target_docs: frozenset[str] | None,
    *,
    top_k: int = 10,
    rrf_k: int = DEFAULT_RRF_K,
    candidate_pages: int = DEFAULT_CANDIDATE_PAGES,
) -> list[PageHit]:
    """Run keyword_or, vector_exact, or hybrid_rrf_k60 using the same optional doc filter."""
    if method == "keyword_or":
        if target_docs is None:
            return keyword_search_pages(conn, query, top_k=top_k)
        return keyword_search_pages_in_docs(conn, query, target_docs, top_k=top_k)
    if method == "vector_exact":
        if target_docs is None:
            return vector_search_pages(conn, query_embedding, top_k=top_k)
        return vector_search_pages_in_docs(conn, query_embedding, target_docs, top_k=top_k)
    if method == "hybrid_rrf_k60":
        if target_docs is None:
            return hybrid_rrf_search_pages(
                conn,
                query,
                query_embedding,
                top_k=top_k,
                k=rrf_k,
                candidate_pages=candidate_pages,
            )
        kw = keyword_search_pages_in_docs(conn, query, target_docs, top_k=candidate_pages)
        vec = vector_search_pages_in_docs(conn, query_embedding, target_docs, top_k=candidate_pages)
        return reciprocal_rank_fusion([kw, vec], k=rrf_k, top_k=top_k)
    raise ValueError(f"Unknown qfilter retrieval method: {method}")
