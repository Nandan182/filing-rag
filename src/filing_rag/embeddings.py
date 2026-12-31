"""Local CPU embeddings via BAAI/bge-small-en-v1.5 with strict no-truncation checks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from filing_rag.config import (
    BGE_QUERY_PREFIX,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    DEFAULT_MAX_MODEL_TOKENS,
)
from filing_rag.pdf_chunker import HFOffsetTokenizer, TextChunk
from filing_rag.retrievers import validate_query_text

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class LocalEmbedder:
    """Lazy-loading wrapper around SentenceTransformer (CPU, normalized 384-dim float32)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        revision: str = DEFAULT_EMBEDDING_REVISION,
        expected_dim: int = DEFAULT_EMBEDDING_DIM,
        max_model_tokens: int = DEFAULT_MAX_MODEL_TOKENS,
    ) -> None:
        if not _REVISION_RE.fullmatch(revision):
            raise ValueError("Model revision must be a pinned 40-char lowercase hex commit SHA.")
        self.model_name = model_name
        self.revision = revision
        self.expected_dim = expected_dim
        self.max_model_tokens = max_model_tokens
        self._model: object | None = None
        self._offset_tok: HFOffsetTokenizer | None = None

    def _ensure_loaded(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_name,
                device="cpu",
                revision=self.revision,
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True},
            )
            actual_max = int(getattr(model, "max_seq_length", self.max_model_tokens))
            if actual_max < self.max_model_tokens:
                raise ValueError(
                    f"Model max_seq_length ({actual_max}) < expected ({self.max_model_tokens})."
                )
            model.max_seq_length = self.max_model_tokens
            get_dim = getattr(model, "get_embedding_dimension", None)
            dim = get_dim() if callable(get_dim) else model.get_sentence_embedding_dimension()
            if dim != self.expected_dim:
                raise ValueError(
                    f"Model embedding dimension ({dim}) != expected ({self.expected_dim})."
                )
            self._model = model
            self._offset_tok = HFOffsetTokenizer(model.tokenizer)
        return self._model

    @property
    def tokenizer(self) -> HFOffsetTokenizer:
        self._ensure_loaded()
        if self._offset_tok is None:
            raise RuntimeError("Tokenizer failed to initialize.")
        return self._offset_tok

    def embed_chunks(
        self,
        chunks: Sequence[TextChunk],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Embed document chunks (no prefix) and refuse any chunk that would be truncated."""
        if not chunks:
            return []
        model = self._ensure_loaded()
        tok = self.tokenizer
        texts: list[str] = []
        for ch in chunks:
            total = tok.count_total_tokens(ch.text)
            if total > self.max_model_tokens:
                raise ValueError(
                    f"Refusing to truncate chunk {ch.doc_name} p.{ch.page_num} c.{ch.chunk_index}: "
                    f"{total} tokens > {self.max_model_tokens}."
                )
            texts.append(ch.text)

        vectors = model.encode(  # type: ignore[attr-defined]
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
    ) -> list[list[float]]:
        """Embed sanitized free-form passages (no prefix) without silent truncation."""
        if not texts:
            return []
        model = self._ensure_loaded()
        tok = self.tokenizer
        cleaned_texts: list[str] = []
        for idx, raw in enumerate(texts):
            clean = validate_query_text(raw, max_chars=8_000)
            total = tok.count_total_tokens(clean)
            if total > self.max_model_tokens:
                raise ValueError(
                    f"Refusing to truncate text[{idx}]: {total} tokens > {self.max_model_tokens}."
                )
            cleaned_texts.append(clean)

        vectors = model.encode(  # type: ignore[attr-defined]
            cleaned_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_texts_windowed(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        window_tokens: int = 448,
        overlap_tokens: int = 64,
    ) -> list[list[float]]:
        """Embed arbitrarily long sanitized passages via normalized sliding windows (no truncation)."""
        if not texts:
            return []
        import math

        model = self._ensure_loaded()
        tok = self.tokenizer
        flat_windows: list[str] = []
        slices: list[tuple[int, int]] = []
        step = max(1, window_tokens - overlap_tokens)

        for raw in texts:
            clean = validate_query_text(raw, max_chars=20_000)
            total = tok.count_total_tokens(clean)
            if total <= self.max_model_tokens:
                start = len(flat_windows)
                flat_windows.append(clean)
                slices.append((start, start + 1))
                continue
            offsets = tok.encode_offsets(clean)
            start = len(flat_windows)
            pos = 0
            while pos < len(offsets):
                end = min(len(offsets), pos + window_tokens)
                snippet = clean[offsets[pos][0] : offsets[end - 1][1]].strip()
                while (
                    snippet
                    and tok.count_total_tokens(snippet) > self.max_model_tokens
                    and end > pos + 1
                ):
                    end = max(pos + 1, end - 8)
                    snippet = clean[offsets[pos][0] : offsets[end - 1][1]].strip()
                if snippet:
                    flat_windows.append(snippet)
                if end >= len(offsets):
                    break
                pos += step
            slices.append((start, len(flat_windows)))

        win_vecs = model.encode(  # type: ignore[attr-defined]
            flat_windows,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        out: list[list[float]] = []
        for s_idx, e_idx in slices:
            if e_idx - s_idx == 1:
                out.append([float(x) for x in win_vecs[s_idx]])
                continue
            dim = len(win_vecs[s_idx])
            avg = [0.0] * dim
            for wi in range(s_idx, e_idx):
                for d in range(dim):
                    avg[d] += float(win_vecs[wi][d])
            norm = math.sqrt(sum(v * v for v in avg))
            out.append([v / norm for v in avg] if norm > 0.0 else avg)
        return out

    def embed_query(self, query: str) -> list[float]:
        """Embed one retrieval query using BGE v1.5's recommended query instruction prefix."""
        cleaned = validate_query_text(query)
        model = self._ensure_loaded()
        prefixed = f"{BGE_QUERY_PREFIX}{cleaned}"
        tok = self.tokenizer
        if tok.count_total_tokens(prefixed) > self.max_model_tokens:
            raise ValueError(f"Query exceeds {self.max_model_tokens} tokens after BGE prefix.")
        vec = model.encode(  # type: ignore[attr-defined]
            [prefixed],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return [float(x) for x in vec]
