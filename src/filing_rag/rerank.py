"""Local cross-encoder reranker with token-bounded windowing (no silent 512-token truncation).

Status: kept off by default (not wired into `answer`). On the 50 tuning questions,
`cross-encoder/ms-marco-MiniLM-L-6-v2` lifted recall@5 modestly on 5/6 pools (+0.01 to +0.10)
but lowered MRR@10 on 5/6 pools and increased p95 latency 20-34x (8.1-14.1 s vs ~400 ms).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from filing_rag.config import (
    DEFAULT_RERANKER_MAX_TOKENS,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RERANKER_REVISION,
    DEFAULT_RERANKER_WINDOW_OVERLAP,
)
from filing_rag.retrievers import PageHit, validate_query_text

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class PairTokenizer(Protocol):
    """Minimal protocol satisfied by HuggingFace fast tokenizers and test fakes."""

    def encode_offsets(self, text: str) -> list[tuple[int, int]]: ...
    def count_pair_tokens(self, query: str, text: str) -> int: ...
    def count_query_tokens(self, query: str) -> int: ...
    def special_pair_tokens(self) -> int: ...


class HFPairTokenizer:
    """Adapter around a HuggingFace fast tokenizer for exact non-truncated pair checks."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self._tok(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        return [(int(s), int(e)) for s, e in encoded["offset_mapping"] if e > s]

    def count_query_tokens(self, query: str) -> int:
        ids = self._tok.encode(query, add_special_tokens=False, truncation=False)
        return len(ids)

    def special_pair_tokens(self) -> int:
        return int(self._tok.num_special_tokens_to_add(pair=True))

    def count_pair_tokens(self, query: str, text: str) -> int:
        ids = self._tok.encode(query, text, add_special_tokens=True, truncation=False)
        return len(ids)


@dataclass(frozen=True)
class RerankPairWindow:
    """One verified (query, chunk_window) pair guaranteed to fit within max_seq_length."""

    doc_name: str
    page_num: int
    chunk_index: int
    window_index: int
    text: str
    pair_tokens: int


def build_chunk_windows(
    query: str,
    chunk_text: str,
    tokenizer: PairTokenizer,
    *,
    max_seq_length: int = DEFAULT_RERANKER_MAX_TOKENS,
    window_overlap_tokens: int = DEFAULT_RERANKER_WINDOW_OVERLAP,
) -> list[tuple[str, int]]:
    """Split chunk_text into overlapping windows so (query + window + specials) <= max_seq_length.

    Never silently truncates: every returned (window_text, pair_token_count) is verified.
    """
    safe_query = validate_query_text(query)
    text = chunk_text.strip()
    if not text:
        return []
    if max_seq_length <= 8:
        raise ValueError("max_seq_length must be > 8.")

    query_toks = tokenizer.count_query_tokens(safe_query)
    special_toks = tokenizer.special_pair_tokens()
    budget = max_seq_length - query_toks - special_toks
    if budget <= 0:
        raise ValueError(
            f"Query alone leaves no token budget for chunk ({query_toks} + {special_toks} >= {max_seq_length})."
        )

    # Fast path when whole chunk already fits within max_seq_length.
    whole_count = tokenizer.count_pair_tokens(safe_query, text)
    if whole_count <= max_seq_length:
        return [(text, whole_count)]

    offsets = tokenizer.encode_offsets(text)
    if not offsets:
        return []

    overlap = min(max(0, window_overlap_tokens), max(0, budget - 1))
    step = max(1, budget - overlap)
    windows: list[tuple[str, int]] = []
    start_tok = 0

    while start_tok < len(offsets):
        end_tok = min(len(offsets), start_tok + budget)
        snippet = text[offsets[start_tok][0] : offsets[end_tok - 1][1]].strip()
        pair_count = tokenizer.count_pair_tokens(safe_query, snippet) if snippet else 0

        # Defensive shrink if wordpiece boundary re-tokenization adds extra tokens.
        while snippet and pair_count > max_seq_length and end_tok > start_tok + 1:
            end_tok = max(start_tok + 1, end_tok - 8)
            snippet = text[offsets[start_tok][0] : offsets[end_tok - 1][1]].strip()
            pair_count = tokenizer.count_pair_tokens(safe_query, snippet) if snippet else 0

        if pair_count > max_seq_length:
            raise ValueError(
                f"Window exceeds reranker max_seq_length ({pair_count} > {max_seq_length})."
            )
        if snippet:
            windows.append((snippet, pair_count))
        if end_tok >= len(offsets):
            break
        start_tok = max(start_tok + 1, start_tok + step)

    return windows


def rerank_pages_with_scorer(
    query: str,
    candidates: Sequence[PageHit],
    chunks_by_page: Mapping[tuple[str, int], Sequence[str]],
    tokenizer: PairTokenizer,
    score_pairs: Any,
    *,
    max_seq_length: int = DEFAULT_RERANKER_MAX_TOKENS,
    window_overlap_tokens: int = DEFAULT_RERANKER_WINDOW_OVERLAP,
    top_k: int = 10,
) -> tuple[list[PageHit], dict[str, int]]:
    """Rerank candidate pages by max(window_logit) across all chunks without silent truncation.

    Returns (reranked_hits, stats) where stats reports windows scored, max_pair_tokens,
    and chunks_split_into_windows.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not candidates:
        return [], {"pairs_scored": 0, "max_pair_tokens": 0, "chunks_split": 0}

    safe_query = validate_query_text(query)
    windows: list[RerankPairWindow] = []
    chunks_split = 0
    max_pair_tokens = 0

    for hit in candidates:
        key = (hit.doc_name, hit.page_num)
        chunk_texts = chunks_by_page.get(key, ())
        for c_idx, c_text in enumerate(chunk_texts):
            built = build_chunk_windows(
                safe_query,
                c_text,
                tokenizer,
                max_seq_length=max_seq_length,
                window_overlap_tokens=window_overlap_tokens,
            )
            if len(built) > 1:
                chunks_split += 1
            for w_idx, (w_text, tok_cnt) in enumerate(built):
                if tok_cnt > max_pair_tokens:
                    max_pair_tokens = tok_cnt
                windows.append(
                    RerankPairWindow(
                        doc_name=hit.doc_name,
                        page_num=hit.page_num,
                        chunk_index=c_idx,
                        window_index=w_idx,
                        text=w_text,
                        pair_tokens=tok_cnt,
                    )
                )

    if not windows:
        return list(candidates[:top_k]), {
            "pairs_scored": 0,
            "max_pair_tokens": 0,
            "chunks_split": 0,
        }

    pairs = [(safe_query, w.text) for w in windows]
    raw_scores = score_pairs(pairs)
    if len(raw_scores) != len(windows):
        raise ValueError("Scorer returned wrong number of scores.")

    best_page_score: dict[tuple[str, int], float] = {}
    orig_rank = {(h.doc_name, h.page_num): idx for idx, h in enumerate(candidates, start=1)}
    for w, sc in zip(windows, raw_scores, strict=True):
        key = (w.doc_name, w.page_num)
        val = float(sc)
        if key not in best_page_score or val > best_page_score[key]:
            best_page_score[key] = val

    # Preserve any candidate lacking chunk text below scored candidates deterministically.
    for h in candidates:
        key = (h.doc_name, h.page_num)
        if key not in best_page_score:
            best_page_score[key] = float("-inf")

    ordered = sorted(
        best_page_score.items(),
        key=lambda item: (-item[1], orig_rank[item[0]], item[0][0], item[0][1]),
    )[:top_k]

    reranked = [
        PageHit(doc_name=key[0], page_num=key[1], score=score, rank=idx)
        for idx, (key, score) in enumerate(ordered, start=1)
    ]
    return reranked, {
        "pairs_scored": len(windows),
        "max_pair_tokens": max_pair_tokens,
        "chunks_split": chunks_split,
    }


class LocalReranker:
    """Lazy-loading CPU cross-encoder reranker (pinned SHA, safetensors, no trust_remote_code)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        revision: str = DEFAULT_RERANKER_REVISION,
        max_seq_length: int = DEFAULT_RERANKER_MAX_TOKENS,
        window_overlap_tokens: int = DEFAULT_RERANKER_WINDOW_OVERLAP,
        batch_size: int = 32,
    ) -> None:
        if not _REVISION_RE.fullmatch(revision):
            raise ValueError("Reranker revision must be a pinned 40-char lowercase hex SHA.")
        self.model_name = model_name
        self.revision = revision
        self.max_seq_length = int(max_seq_length)
        self.window_overlap_tokens = int(window_overlap_tokens)
        self.batch_size = max(1, int(batch_size))
        self._tokenizer: Any = None
        self._pair_tok: HFPairTokenizer | None = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                self.model_name,
                revision=self.revision,
                trust_remote_code=False,
                use_fast=True,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                revision=self.revision,
                trust_remote_code=False,
                use_safetensors=True,
            )
            model.eval()
            self._tokenizer = tok
            self._pair_tok = HFPairTokenizer(tok)
            self._model = model

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score pre-windowed (query, passage) pairs with truncation explicitly disabled."""
        if not pairs:
            return []
        self._ensure_loaded()
        import torch

        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                queries = [q for q, _ in batch]
                passages = [p for _, p in batch]
                encoded = self._tokenizer(
                    queries,
                    passages,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
                seq_len = int(encoded["input_ids"].shape[1])
                if seq_len > self.max_seq_length:
                    raise ValueError(
                        f"Refusing silently truncated reranker batch ({seq_len} > {self.max_seq_length})."
                    )
                logits = self._model(**encoded).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    vals = logits.squeeze(1).tolist()
                elif logits.ndim == 2:
                    vals = logits[:, -1].tolist()
                else:
                    vals = logits.tolist()
                if isinstance(vals, float):
                    vals = [vals]
                scores.extend(float(v) for v in vals)
        return scores

    def rerank_pages(
        self,
        query: str,
        candidates: Sequence[PageHit],
        chunks_by_page: Mapping[tuple[str, int], Sequence[str]],
        *,
        top_k: int = 10,
    ) -> tuple[list[PageHit], dict[str, int]]:
        self._ensure_loaded()
        if self._pair_tok is None:
            raise RuntimeError("Reranker tokenizer failed to initialize.")
        return rerank_pages_with_scorer(
            query,
            candidates,
            chunks_by_page,
            self._pair_tok,
            self.score_pairs,
            max_seq_length=self.max_seq_length,
            window_overlap_tokens=self.window_overlap_tokens,
            top_k=top_k,
        )
