"""Page-preserving PDF extraction and tokenizer-sized chunking with zero truncation."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from filing_rag.config import (
    DEFAULT_CHUNK_CONTENT_TOKENS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_MAX_MODEL_TOKENS,
    LOW_TEXT_CHAR_THRESHOLD,
    MAX_PAGE_TEXT_CHARS,
    MAX_PARSE_SECONDS,
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
)
from filing_rag.dataset import QuestionRecord
from filing_rag.text_safety import flag_prompt_injection, strip_hidden_chars

_WORD_RE = re.compile(r"[a-z0-9]+")


class OffsetTokenizer(Protocol):
    """Minimal protocol satisfied by HuggingFace fast tokenizers and test fakes."""

    def encode_offsets(self, text: str) -> list[tuple[int, int]]: ...
    def count_total_tokens(self, text: str) -> int: ...


class HFOffsetTokenizer:
    """Adapter around a HuggingFace fast tokenizer ensuring exact character slices."""

    def __init__(self, tokenizer: object) -> None:
        self._tok = tokenizer

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self._tok(  # type: ignore[operator]
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        return [(int(s), int(e)) for s, e in encoded["offset_mapping"] if e > s]

    def count_total_tokens(self, text: str) -> int:
        ids = self._tok.encode(text, add_special_tokens=True, truncation=False)  # type: ignore[attr-defined]
        return len(ids)


@dataclass(frozen=True)
class ParsedPage:
    """Single extracted PDF page with 1-based page number."""

    doc_name: str
    page_num: int  # 1-based
    text: str


@dataclass(frozen=True)
class DocumentParseResult:
    """Outcome of parsing one PDF; failures, low-text pages, and flags are recorded."""

    doc_name: str
    page_count: int
    pages: tuple[ParsedPage, ...]
    status: str  # "ok", "partial", or "failed"
    error: str | None = None
    empty_pages: tuple[int, ...] = ()
    low_text_pages: tuple[
        tuple[int, int], ...
    ] = ()  # (page_num, char_count) where char_count < threshold
    flagged_pages: tuple[tuple[int, tuple[str, ...]], ...] = ()  # (page_num, rule_ids)
    hidden_chars_removed: int = 0


@dataclass(frozen=True)
class TextChunk:
    """Single tokenizer-bounded chunk tied to an exact 1-based PDF page."""

    doc_name: str
    page_num: int  # 1-based
    chunk_index: int
    text: str
    token_count: int  # total tokens including special tokens
    content_hash: str


def _sanitize_text_with_stats(raw: str) -> tuple[str, int]:
    # Preserve NUL-to-space replacement so word boundaries stay intact, then strip
    # remaining hidden/control/bidi Unicode characters and cap per-page length.
    spaced = raw.replace("\x00", " ")
    cleaned, removed = strip_hidden_chars(spaced)
    if len(cleaned) > MAX_PAGE_TEXT_CHARS:
        cleaned = cleaned[:MAX_PAGE_TEXT_CHARS]
    return cleaned.strip(), removed


def _sanitize_text(raw: str) -> str:
    cleaned, _ = _sanitize_text_with_stats(raw)
    return cleaned


def parse_pdf_pages(
    doc_name: str,
    pdf_path: Path,
    *,
    max_parse_seconds: float = MAX_PARSE_SECONDS,
    low_text_threshold: int = LOW_TEXT_CHAR_THRESHOLD,
    clock: Callable[[], float] = time.monotonic,
) -> DocumentParseResult:
    """Extract text page-by-page using pypdf strictly as untrusted data."""
    if max_parse_seconds <= 0:
        raise ValueError("max_parse_seconds must be positive.")
    if low_text_threshold < 0:
        raise ValueError("low_text_threshold must be non-negative.")
    if not pdf_path.is_file():
        return DocumentParseResult(doc_name, 0, (), "failed", "PDF file missing.")
    size = pdf_path.stat().st_size
    if size == 0:
        return DocumentParseResult(doc_name, 0, (), "failed", "PDF file is empty.")
    if size > MAX_PDF_BYTES:
        return DocumentParseResult(
            doc_name, 0, (), "failed", f"PDF exceeds max size ({size} > {MAX_PDF_BYTES})."
        )

    deadline = clock() + max_parse_seconds
    try:
        reader = PdfReader(str(pdf_path), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                return DocumentParseResult(
                    doc_name, 0, (), "failed", f"PDF decrypt error: {type(exc).__name__}"
                )
            if not decrypted:
                return DocumentParseResult(doc_name, 0, (), "failed", "PDF is password-protected.")
        total_pages = len(reader.pages)
        if total_pages == 0:
            return DocumentParseResult(doc_name, 0, (), "failed", "PDF has zero pages.")
        if total_pages > MAX_PDF_PAGES:
            return DocumentParseResult(
                doc_name,
                total_pages,
                (),
                "failed",
                f"PDF exceeds max pages ({total_pages} > {MAX_PDF_PAGES}).",
            )
    except (PdfReadError, ValueError, OSError, RuntimeError, Exception) as exc:
        return DocumentParseResult(
            doc_name, 0, (), "failed", f"PDF open error: {type(exc).__name__}"
        )

    if clock() > deadline:
        return DocumentParseResult(
            doc_name,
            total_pages,
            (),
            "failed",
            f"PDF parse exceeded time limit ({max_parse_seconds:.1f}s).",
        )

    pages: list[ParsedPage] = []
    empty_pages: list[int] = []
    low_text_pages: list[tuple[int, int]] = []
    flagged_pages: list[tuple[int, tuple[str, ...]]] = []
    hidden_removed_total = 0
    page_errors = 0
    for idx, page in enumerate(reader.pages, start=1):
        if clock() > deadline:
            return DocumentParseResult(
                doc_name,
                total_pages,
                (),
                "failed",
                f"PDF parse exceeded time limit ({max_parse_seconds:.1f}s).",
            )
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            page_errors += 1
            raw_text = ""
        text, removed = _sanitize_text_with_stats(raw_text)
        hidden_removed_total += removed
        if clock() > deadline:
            return DocumentParseResult(
                doc_name,
                total_pages,
                (),
                "failed",
                f"PDF parse exceeded time limit ({max_parse_seconds:.1f}s).",
            )
        char_count = len(text)
        if char_count == 0:
            empty_pages.append(idx)
        if char_count < low_text_threshold:
            low_text_pages.append((idx, char_count))
        if text:
            flags = flag_prompt_injection(text)
            if flags:
                flagged_pages.append((idx, flags))
            pages.append(ParsedPage(doc_name=doc_name, page_num=idx, text=text))

    if not pages:
        return DocumentParseResult(
            doc_name,
            total_pages,
            (),
            "failed",
            f"No extractable text found (page_errors={page_errors}).",
            empty_pages=tuple(empty_pages),
            low_text_pages=tuple(low_text_pages),
            flagged_pages=tuple(flagged_pages),
            hidden_chars_removed=hidden_removed_total,
        )
    if page_errors > 0:
        return DocumentParseResult(
            doc_name,
            total_pages,
            tuple(pages),
            "partial",
            f"{page_errors} page(s) failed text extraction.",
            empty_pages=tuple(empty_pages),
            low_text_pages=tuple(low_text_pages),
            flagged_pages=tuple(flagged_pages),
            hidden_chars_removed=hidden_removed_total,
        )
    return DocumentParseResult(
        doc_name,
        total_pages,
        tuple(pages),
        "ok",
        None,
        empty_pages=tuple(empty_pages),
        low_text_pages=tuple(low_text_pages),
        flagged_pages=tuple(flagged_pages),
        hidden_chars_removed=hidden_removed_total,
    )


def build_page_health_report(
    results: Sequence[DocumentParseResult],
    *,
    low_text_threshold: int = LOW_TEXT_CHAR_THRESHOLD,
) -> dict[str, Any]:
    """Summarize low-text/empty pages, hidden chars removed, and injection flags (no text)."""
    low_text_entries: list[dict[str, Any]] = []
    flagged_entries: list[dict[str, Any]] = []
    total_pages = 0
    total_empty = 0
    total_hidden_removed = 0
    docs_with_hidden = 0

    for res in results:
        total_pages += res.page_count
        total_empty += len(res.empty_pages)
        total_hidden_removed += res.hidden_chars_removed
        if res.hidden_chars_removed > 0:
            docs_with_hidden += 1
        for page_num, char_count in res.low_text_pages:
            low_text_entries.append(
                {
                    "doc_name": res.doc_name,
                    "page_num": page_num,
                    "char_count": char_count,
                }
            )
        for page_num, rules in res.flagged_pages:
            flagged_entries.append(
                {
                    "doc_name": res.doc_name,
                    "page_num": page_num,
                    "rules": list(rules),
                }
            )

    return {
        "low_text_char_threshold": low_text_threshold,
        "documents_total": len(results),
        "pages_total": total_pages,
        "empty_page_count": total_empty,
        "low_text_page_count": len(low_text_entries),
        "docs_with_hidden_chars": docs_with_hidden,
        "hidden_chars_removed_total": total_hidden_removed,
        "injection_flagged_page_count": len(flagged_entries),
        "low_text_pages": low_text_entries,
        "injection_flagged_pages": flagged_entries,
    }


def chunk_page_tokens(
    page: ParsedPage,
    tokenizer: OffsetTokenizer,
    *,
    max_content_tokens: int = DEFAULT_CHUNK_CONTENT_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
    max_model_tokens: int = DEFAULT_MAX_MODEL_TOKENS,
) -> list[TextChunk]:
    """Chunk one page using tokenizer offsets and guarantee zero truncation.

    Every emitted chunk is verified against `tokenizer.count_total_tokens(text) <= max_model_tokens`.
    """
    text = page.text.strip()
    if not text:
        return []
    if max_content_tokens <= 0 or max_content_tokens >= max_model_tokens:
        raise ValueError("max_content_tokens must be in (0, max_model_tokens).")
    if overlap_tokens < 0 or overlap_tokens >= max_content_tokens:
        raise ValueError("overlap_tokens must be in [0, max_content_tokens).")

    offsets = tokenizer.encode_offsets(text)
    if not offsets:
        return []

    chunks: list[TextChunk] = []
    start_tok = 0
    step = max_content_tokens - overlap_tokens

    while start_tok < len(offsets):
        end_tok = min(len(offsets), start_tok + max_content_tokens)
        char_start = offsets[start_tok][0]
        char_end = offsets[end_tok - 1][1]
        snippet = text[char_start:char_end].strip()

        # Defensive shrink if boundary normalization adds special/wordpiece tokens.
        total_toks = tokenizer.count_total_tokens(snippet) if snippet else 0
        while snippet and total_toks > max_model_tokens and end_tok > start_tok + 1:
            end_tok = max(start_tok + 1, end_tok - 8)
            snippet = text[offsets[start_tok][0] : offsets[end_tok - 1][1]].strip()
            total_toks = tokenizer.count_total_tokens(snippet)

        if total_toks > max_model_tokens:
            raise ValueError(
                f"Chunk exceeds model max_model_tokens ({total_toks} > {max_model_tokens}) "
                f"at {page.doc_name} p.{page.page_num}."
            )

        if snippet:
            digest = hashlib.sha256(snippet.encode("utf-8")).hexdigest()
            chunks.append(
                TextChunk(
                    doc_name=page.doc_name,
                    page_num=page.page_num,
                    chunk_index=len(chunks),
                    text=snippet,
                    token_count=total_toks,
                    content_hash=digest,
                )
            )

        if end_tok >= len(offsets):
            break
        start_tok = max(start_tok + 1, end_tok - overlap_tokens) if step > 0 else end_tok

    return chunks


def assert_no_truncated_chunks(
    chunks: Sequence[TextChunk],
    tokenizer: OffsetTokenizer,
    *,
    max_model_tokens: int = DEFAULT_MAX_MODEL_TOKENS,
) -> int:
    """Verify every chunk fits within max_model_tokens; returns max observed total token count."""
    max_seen = 0
    for ch in chunks:
        actual = tokenizer.count_total_tokens(ch.text)
        if actual > max_model_tokens:
            raise ValueError(
                f"Truncated chunk detected: {ch.doc_name} p.{ch.page_num} c.{ch.chunk_index} "
                f"has {actual} tokens (> {max_model_tokens})."
            )
        if actual > max_seen:
            max_seen = actual
    return max_seen


def _token_overlap(needle: str, haystack: str) -> float:
    n_toks = set(_WORD_RE.findall(needle.lower()))
    if not n_toks:
        return 0.0
    h_toks = set(_WORD_RE.findall(haystack.lower()))
    return len(n_toks & h_toks) / len(n_toks)


def verify_evidence_page_alignment(
    records: Sequence[QuestionRecord],
    pages_by_doc: dict[str, dict[int, str]],
    *,
    threshold: float = 0.6,
) -> dict[str, int]:
    """Cross-check 1-based evidence page numbers against extracted PDF page text.

    Returns aggregate counts only (never prints or stores evidence text).
    """
    exact = 0
    shifted_minus_1 = 0
    shifted_plus_1 = 0
    missing_doc = 0
    unmatched = 0
    empty_evidence = 0

    for rec in records:
        for ev in rec.evidence:
            if not ev.evidence_text.strip():
                empty_evidence += 1
                continue
            doc_pages = pages_by_doc.get(ev.doc_name)
            if not doc_pages:
                missing_doc += 1
                continue
            s_exact = _token_overlap(ev.evidence_text, doc_pages.get(ev.page_num, ""))
            s_prev = _token_overlap(ev.evidence_text, doc_pages.get(ev.page_num - 1, ""))
            s_next = _token_overlap(ev.evidence_text, doc_pages.get(ev.page_num + 1, ""))
            if s_exact >= threshold and s_exact >= s_prev and s_exact >= s_next:
                exact += 1
            elif s_prev >= threshold and s_prev > s_exact and s_prev >= s_next:
                shifted_minus_1 += 1
            elif s_next >= threshold and s_next > s_exact and s_next > s_prev:
                shifted_plus_1 += 1
            else:
                unmatched += 1

    return {
        "total_evidence_items": sum(len(r.evidence) for r in records),
        "exact_page_match": exact,
        "best_match_prev_page": shifted_minus_1,
        "best_match_next_page": shifted_plus_1,
        "missing_doc": missing_doc,
        "below_threshold": unmatched,
        "empty_evidence": empty_evidence,
    }
