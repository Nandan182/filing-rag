"""Experimental retrieval strategies for Step 3 (tune-only ablations, zero schema mutation)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from filing_rag.ablations import parse_doc_metadata
from filing_rag.config import MAX_PAGE_TEXT_CHARS
from filing_rag.retrievers import PageHit
from filing_rag.text_safety import strip_hidden_chars

_METRIC_Q_RE = re.compile(
    r"\b(revenue|revenues|sales|net income|operating income|gross profit|gross margin|"
    r"operating margin|ebitda|ebit|eps|earnings per share|total assets|assets|"
    r"liabilities|equity|stockholders|cash|cash flow|capex|capital expenditure|"
    r"debt|accounts receivable|inventory|depreciation|amortization|d&a|free cash|"
    r"balance sheet|income statement|statement of operations|cash flows|"
    r"return on|roic|roe|roa|ratio|turnover|working capital|dividend)\b",
    re.IGNORECASE,
)

_FIN_STMT_HEADER_RE = re.compile(
    r"\b(?:"
    r"consolidated\s+statements?\s+of\s+(?:operations|income|earnings|cash\s+flows|"
    r"comprehensive\s+income|stockholders['’]?\s+equity|shareholders['’]?\s+equity|"
    r"financial\s+position)|"
    r"condensed\s+consolidated\s+(?:statements?\s+of\s+(?:operations|income|cash\s+flows)|"
    r"balance\s+sheets?)|"
    r"consolidated\s+balance\s+sheets?"
    r")\b",
    re.IGNORECASE,
)

_SEC_HEAD_HINT_RE = re.compile(
    r"\b(item\s+(?:1[abc]?|2|3|4|5|6|7a?|8|9[abc]?|1[0-5])\b[^\n]{0,80})",
    re.IGNORECASE,
)

_COMPANY_DISPLAY: Mapping[str, str] = {
    "3m": "3M",
    "activisionblizzard": "Activision Blizzard",
    "adobe": "Adobe",
    "aes": "AES",
    "amazon": "Amazon",
    "amcor": "Amcor",
    "amd": "AMD",
    "americanexpress": "American Express",
    "americanwaterworks": "American Water Works",
    "bestbuy": "Best Buy",
    "block": "Block",
    "boeing": "Boeing",
    "cocacola": "Coca-Cola",
    "corning": "Corning",
    "costco": "Costco",
    "cvshealth": "CVS Health",
    "footlocker": "Foot Locker",
    "generalmills": "General Mills",
    "johnsonjohnson": "Johnson & Johnson",
    "jpmorgan": "JPMorgan Chase",
    "kraftheinz": "Kraft Heinz",
    "lockheedmartin": "Lockheed Martin",
    "mgmresorts": "MGM Resorts",
    "microsoft": "Microsoft",
    "netflix": "Netflix",
    "nike": "Nike",
    "paypal": "PayPal",
    "pepsico": "PepsiCo",
    "pfizer": "Pfizer",
    "ultabeauty": "Ulta Beauty",
    "verizon": "Verizon",
    "walmart": "Walmart",
}


def detect_section_hint(page_text: str) -> str:
    """Best-effort short section label from the top of a PDF page (empty when absent)."""
    head = page_text[:600]
    m_fs = _FIN_STMT_HEADER_RE.search(head)
    if m_fs:
        return re.sub(r"\s+", " ", m_fs.group(0)).strip()[:80]
    m_item = _SEC_HEAD_HINT_RE.search(head)
    if m_item:
        return re.sub(r"\s+", " ", m_item.group(1)).strip()[:80]
    return ""


def format_chunk_prefix(doc_name: str, page_num: int, page_text: str = "") -> str:
    """Build metadata prefix: company, year/quarter, filing type, page, and optional section."""
    meta = parse_doc_metadata(doc_name)
    company = _COMPANY_DISPLAY.get(meta.slug, meta.slug)
    period = f"{meta.year or 'unknown'}" + (f" {meta.quarter.upper()}" if meta.quarter else "")
    form = (meta.form or "filing").upper()
    section = detect_section_hint(page_text)
    parts = [f"Company: {company}", f"Period: {period}", f"Form: {form}", f"Page: {int(page_num)}"]
    if section:
        parts.append(f"Section: {section}")
    return "[" + " | ".join(parts) + "]\n"


def is_metric_question(question: str) -> bool:
    """Heuristic question-only check for financial-statement metric questions."""
    return bool(_METRIC_Q_RE.search(question))


def is_financial_statement_page(page_text: str) -> bool:
    """Detect primary financial statement pages from header + numeric density."""
    if not page_text:
        return False
    head = page_text[:1_000]
    if not _FIN_STMT_HEADER_RE.search(head):
        return False
    # Require numeric density so a table-of-contents mention is NOT boosted as a statement page.
    num_hits = len(re.findall(r"\d[\d,]*(?:\.\d+)?", page_text))
    return num_hits >= 15


def apply_financial_statement_boost(
    hits: Sequence[PageHit],
    page_texts: Mapping[tuple[str, int], str],
    question: str,
    *,
    boost: float = 0.04,
    top_k: int = 10,
) -> list[PageHit]:
    """Boost primary financial statement pages strictly for metric questions (re-ranked)."""
    if not hits or top_k <= 0:
        return []
    if not is_metric_question(question) or boost <= 0.0:
        return list(hits[:top_k])
    rescored = []
    for h in hits:
        txt = page_texts.get((h.doc_name, h.page_num), "")
        bonus = float(boost) if is_financial_statement_page(txt) else 0.0
        rescored.append((h.doc_name, h.page_num, h.score + bonus))
    rescored.sort(key=lambda item: (-item[2], item[0], item[1]))
    return [
        PageHit(doc_name=dn, page_num=pg, score=sc, rank=idx)
        for idx, (dn, pg, sc) in enumerate(rescored[:top_k], start=1)
    ]


def _cosine(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v, strict=True))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (nu * nv)


def _mean_normalize(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        for i in range(dim):
            acc[i] += float(v[i])
    norm = math.sqrt(sum(x * x for x in acc))
    return [x / norm for x in acc] if norm > 0.0 else acc


def score_pages_then_chunks(
    query_vec: Sequence[float],
    chunks_by_page: Mapping[tuple[str, int], Sequence[Sequence[float]]],
    *,
    page_weight: float = 0.5,
    top_k: int = 10,
) -> list[PageHit]:
    """Score whole page (mean-pooled chunk vector) first, then blend with best chunk score."""
    if not (0.0 <= page_weight <= 1.0):
        raise ValueError("page_weight must be in [0.0, 1.0].")
    if top_k <= 0 or not chunks_by_page:
        return []
    scored: list[tuple[str, int, float]] = []
    for (doc_name, page_num), vecs in chunks_by_page.items():
        if not vecs:
            continue
        page_vec = _mean_normalize(vecs)
        page_score = _cosine(query_vec, page_vec)
        max_chunk = max(_cosine(query_vec, v) for v in vecs)
        blended = page_weight * page_score + (1.0 - page_weight) * max_chunk
        scored.append((doc_name, int(page_num), blended))
    scored.sort(key=lambda item: (-item[2], item[0], item[1]))
    return [
        PageHit(doc_name=dn, page_num=pg, score=sc, rank=idx)
        for idx, (dn, pg, sc) in enumerate(scored[:top_k], start=1)
    ]


def blend_hyde_query_vector(
    orig_vec: Sequence[float],
    hyde_vec: Sequence[float],
    *,
    hyde_weight: float = 0.5,
) -> list[float]:
    """Return L2-normalized blend of original query embedding and HyDE passage embedding."""
    if len(orig_vec) != len(hyde_vec):
        raise ValueError("Query and HyDE vector dimensions must match.")
    w = float(hyde_weight)
    blended = [(1.0 - w) * float(a) + w * float(b) for a, b in zip(orig_vec, hyde_vec, strict=True)]
    norm = math.sqrt(sum(x * x for x in blended))
    return [x / norm for x in blended] if norm > 0.0 else blended


def extract_page_layout_text(pdf_path: Path, page_num_1based: int) -> str:
    """Extract one PDF page using pypdf layout mode (preserves tabular row alignment)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        reader.decrypt("")
    idx = int(page_num_1based) - 1
    if idx < 0 or idx >= len(reader.pages):
        return ""
    raw = reader.pages[idx].extract_text(extraction_mode="layout") or ""
    cleaned, _ = strip_hidden_chars(raw[:MAX_PAGE_TEXT_CHARS])
    # Collapse excess horizontal runs of >4 spaces while keeping columns readable for embedding.
    lines = [re.sub(r"[ \t]{3,}", " | ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)
