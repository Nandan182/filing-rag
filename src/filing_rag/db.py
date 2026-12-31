"""Neon Postgres schema and parameterized ingestion (pgvector exact scan + tsvector GIN)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from filing_rag.config import DEFAULT_EMBEDDING_DIM, MAX_DB_BYTES
from filing_rag.pdf_chunker import DocumentParseResult, TextChunk


def schema_statements(embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> tuple[str, ...]:
    """Return DDL statements. Intentionally NO HNSW/IVFFlat index (exact vector search)."""
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError("embedding_dim must be a positive integer.")
    dim = int(embedding_dim)
    return (
        "CREATE EXTENSION IF NOT EXISTS vector;",
        """
        CREATE TABLE IF NOT EXISTS documents (
            doc_name TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            page_count INTEGER NOT NULL CHECK (page_count >= 0),
            status TEXT NOT NULL CHECK (status IN ('ok', 'partial', 'failed')),
            error TEXT
        );
        """,
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id BIGSERIAL PRIMARY KEY,
            doc_name TEXT NOT NULL REFERENCES documents(doc_name) ON DELETE CASCADE,
            page_num INTEGER NOT NULL CHECK (page_num >= 1),
            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            token_count INTEGER NOT NULL CHECK (token_count >= 1 AND token_count <= 512),
            embedding vector({dim}) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            UNIQUE (doc_name, page_num, chunk_index)
        );
        """,
        "CREATE INDEX IF NOT EXISTS chunks_tsv_gin_idx ON chunks USING GIN (tsv);",
    )


def connect_postgres(database_url: str, *, ensure_vector_extension: bool = False) -> Any:
    """Open a psycopg connection with pgvector adapter registered."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(database_url, connect_timeout=20)
    if ensure_vector_extension:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
    register_vector(conn)
    return conn


def init_schema(conn: Any, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
    with conn.cursor() as cur:
        for stmt in schema_statements(embedding_dim):
            cur.execute(stmt)
    conn.commit()


def upsert_document(conn: Any, doc: DocumentParseResult, sha256: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (doc_name, sha256, page_count, status, error)
            VALUES (%(doc_name)s, %(sha256)s, %(page_count)s, %(status)s, %(error)s)
            ON CONFLICT (doc_name) DO UPDATE SET
                sha256 = EXCLUDED.sha256,
                page_count = EXCLUDED.page_count,
                status = EXCLUDED.status,
                error = EXCLUDED.error
            """,
            {
                "doc_name": doc.doc_name,
                "sha256": sha256,
                "page_count": doc.page_count,
                "status": doc.status,
                "error": doc.error,
            },
        )
    conn.commit()


def upsert_chunks_with_embeddings(
    conn: Any,
    chunks: Sequence[TextChunk],
    embeddings: Sequence[Sequence[float]],
    *,
    expected_dim: int = DEFAULT_EMBEDDING_DIM,
) -> int:
    """Idempotently upsert chunk rows and embeddings using parameterized SQL."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match.")
    if not chunks:
        return 0

    from pgvector import Vector

    params: list[dict[str, Any]] = []
    for ch, vec in zip(chunks, embeddings, strict=True):
        if len(vec) != expected_dim:
            raise ValueError(f"Expected {expected_dim}-dim vector, got {len(vec)}.")
        params.append(
            {
                "doc_name": ch.doc_name,
                "page_num": ch.page_num,
                "chunk_index": ch.chunk_index,
                "content": ch.text,
                "content_hash": ch.content_hash,
                "token_count": ch.token_count,
                "embedding": Vector(vec),
            }
        )

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (doc_name, page_num, chunk_index, content, content_hash, token_count, embedding)
            VALUES (%(doc_name)s, %(page_num)s, %(chunk_index)s, %(content)s, %(content_hash)s, %(token_count)s, %(embedding)s)
            ON CONFLICT (doc_name, page_num, chunk_index) DO UPDATE SET
                content = EXCLUDED.content,
                content_hash = EXCLUDED.content_hash,
                token_count = EXCLUDED.token_count,
                embedding = EXCLUDED.embedding
            """,
            params,
        )
    conn.commit()
    return len(params)


def get_completed_docs(conn: Any) -> dict[str, tuple[str, int]]:
    """Return {doc_name: (sha256, chunk_count)} for status='ok' docs with >= 1 chunk."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.doc_name, d.sha256, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.doc_name = d.doc_name
            WHERE d.status = 'ok'
            GROUP BY d.doc_name, d.sha256
            HAVING COUNT(c.id) > 0
            """
        )
        return {str(name): (str(sha), int(cnt)) for name, sha, cnt in cur.fetchall()}


def upsert_document_and_chunks(
    conn: Any,
    doc: DocumentParseResult,
    sha256: str,
    chunks: Sequence[TextChunk],
    embeddings: Sequence[Sequence[float]],
    *,
    expected_dim: int = DEFAULT_EMBEDDING_DIM,
) -> int:
    """Atomically upsert one document row and all of its chunk embeddings in one transaction."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match.")

    from pgvector import Vector

    params: list[dict[str, Any]] = []
    for ch, vec in zip(chunks, embeddings, strict=True):
        if len(vec) != expected_dim:
            raise ValueError(f"Expected {expected_dim}-dim vector, got {len(vec)}.")
        params.append(
            {
                "doc_name": ch.doc_name,
                "page_num": ch.page_num,
                "chunk_index": ch.chunk_index,
                "content": ch.text,
                "content_hash": ch.content_hash,
                "token_count": ch.token_count,
                "embedding": Vector(vec),
            }
        )

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (doc_name, sha256, page_count, status, error)
            VALUES (%(doc_name)s, %(sha256)s, %(page_count)s, %(status)s, %(error)s)
            ON CONFLICT (doc_name) DO UPDATE SET
                sha256 = EXCLUDED.sha256,
                page_count = EXCLUDED.page_count,
                status = EXCLUDED.status,
                error = EXCLUDED.error
            """,
            {
                "doc_name": doc.doc_name,
                "sha256": sha256,
                "page_count": doc.page_count,
                "status": doc.status,
                "error": doc.error,
            },
        )
        if params:
            cur.executemany(
                """
                INSERT INTO chunks (doc_name, page_num, chunk_index, content, content_hash, token_count, embedding)
                VALUES (%(doc_name)s, %(page_num)s, %(chunk_index)s, %(content)s, %(content_hash)s, %(token_count)s, %(embedding)s)
                ON CONFLICT (doc_name, page_num, chunk_index) DO UPDATE SET
                    content = EXCLUDED.content,
                    content_hash = EXCLUDED.content_hash,
                    token_count = EXCLUDED.token_count,
                    embedding = EXCLUDED.embedding
                """,
                params,
            )
    conn.commit()
    return len(params)


def get_database_size_bytes(conn: Any) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT pg_database_size(current_database())")
        row = cur.fetchone()
        return int(row[0]) if row else 0


def check_storage_under_limit(conn: Any, *, max_bytes: int = MAX_DB_BYTES) -> int:
    size = get_database_size_bytes(conn)
    if size >= max_bytes:
        raise RuntimeError(
            f"Database size ({size} bytes) reached or exceeded limit ({max_bytes} bytes)."
        )
    return size


def get_corpus_counts(conn: Any) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM documents")
        docs = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM chunks")
        chunks = int(cur.fetchone()[0])
    return {"documents": docs, "chunks": chunks}


def update_sanitized_chunks(
    conn: Any,
    rows: Sequence[tuple[int, str, str, int, Sequence[float]]],
    *,
    expected_dim: int = DEFAULT_EMBEDDING_DIM,
) -> int:
    """Atomically update sanitized chunk text, hash, token count, and embedding by primary key.

    Each tuple is (id, cleaned_content, content_hash, token_count, embedding).
    Uses parameterized SQL exclusively; `tsv` regenerates automatically as a stored column.
    """
    if not rows:
        return 0
    from pgvector import Vector

    params: list[dict[str, Any]] = []
    for row_id, cleaned, content_hash, token_count, vec in rows:
        if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id <= 0:
            raise ValueError("Chunk id must be a positive integer.")
        if not isinstance(cleaned, str) or not cleaned.strip():
            raise ValueError("Sanitized chunk content must be non-empty.")
        if "\x00" in cleaned:
            raise ValueError("Sanitized chunk content must not contain NUL bytes.")
        if len(vec) != expected_dim:
            raise ValueError(f"Expected {expected_dim}-dim vector, got {len(vec)}.")
        if token_count < 1 or token_count > 512:
            raise ValueError(f"token_count out of bounds: {token_count}.")
        params.append(
            {
                "id": row_id,
                "content": cleaned,
                "content_hash": content_hash,
                "token_count": int(token_count),
                "embedding": Vector(vec),
            }
        )

    with conn.cursor() as cur:
        cur.executemany(
            """
            UPDATE chunks
            SET content = %(content)s,
                content_hash = %(content_hash)s,
                token_count = %(token_count)s,
                embedding = %(embedding)s
            WHERE id = %(id)s
            """,
            params,
        )
    conn.commit()
    return len(params)
