"""Unit and security tests for filing-rag Step 1 (including failure cases)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from filing_rag.cli import main as cli_main
from filing_rag.config import Config, ConfigError, validate_database_url
from filing_rag.dataset import (
    EvidenceItem,
    QuestionRecord,
    build_company_split,
    evidence_page_to_one_based,
    load_split_plan,
    save_split_plan,
)
from filing_rag.db import (
    schema_statements,
    upsert_chunks_with_embeddings,
    upsert_document_and_chunks,
)
from filing_rag.downloader import (
    DownloadError,
    IntegrityError,
    sha256_file,
    validate_doc_name,
    validate_download_url,
    verify_file_integrity,
    verify_manifest,
)
from filing_rag.evaluate import evaluate_retriever, mrr_at_k, recall_at_k
from filing_rag.pdf_chunker import (
    ParsedPage,
    TextChunk,
    assert_no_truncated_chunks,
    chunk_page_tokens,
    parse_pdf_pages,
    verify_evidence_page_alignment,
)
from filing_rag.retrievers import (
    KEYWORD_OR_SQL,
    PageHit,
    keyword_search_pages,
    reciprocal_rank_fusion,
    validate_query_text,
)


class _WordTokenizer:
    """Simple offset tokenizer counting 1 token per word plus 2 special tokens."""

    _re = re.compile(r"\S+")

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in self._re.finditer(text)]

    def count_total_tokens(self, text: str) -> int:
        return len(self.encode_offsets(text)) + 2


def _make_record(fb_id: str, company: str, doc: str, page_zero: int, ev_text: str = "rev 100") -> QuestionRecord:
    return QuestionRecord(
        financebench_id=fb_id,
        company=company,
        doc_name=doc,
        question=f"Secret question text {fb_id}?",
        evidence=(
            EvidenceItem(
                doc_name=doc,
                page_num_zero_based=page_zero,
                page_num=evidence_page_to_one_based(page_zero),
                evidence_text=ev_text,
            ),
        ),
    )


def test_evidence_page_conversion_zero_to_one_and_validation() -> None:
    assert evidence_page_to_one_based(0) == 1
    assert evidence_page_to_one_based(42) == 43
    for bad in (-1, True, False, "0", 1.5):
        with pytest.raises(ValueError):
            evidence_page_to_one_based(bad)  # type: ignore[arg-type]


def test_company_grouped_split_disjoint_deterministic_and_no_text(tmp_path: Path) -> None:
    records: list[QuestionRecord] = []
    # 15 companies * 10 questions = 150 questions; vary casing/spacing on one company.
    for c_idx in range(15):
        for q_idx in range(10):
            comp = f"Company {c_idx}" if q_idx % 2 == 0 else f"  company  {c_idx} "
            records.append(_make_record(f"q_{c_idx}_{q_idx}", comp, f"DOC_{c_idx}", 0))

    p1 = build_company_split(records, target_tune=50, seed=42)
    p2 = build_company_split(records, target_tune=50, seed=42)
    assert p1 == p2
    assert len(p1.tune_ids) == 50
    assert len(p1.test_ids) == 100
    assert not (set(p1.tune_companies) & set(p1.test_companies))
    assert not (set(p1.tune_ids) & set(p1.test_ids))

    split_file = tmp_path / "splits.json"
    save_split_plan(p1, split_file)
    raw = split_file.read_text(encoding="utf-8")
    assert "Secret question text" not in raw
    assert "rev 100" not in raw
    assert load_split_plan(split_file) == p1

    # Corrupt split file with overlap must fail closed
    corrupt = json.loads(raw)
    corrupt["test_companies"].append(corrupt["tune_companies"][0])
    split_file.write_text(json.dumps(corrupt), encoding="utf-8")
    with pytest.raises(ValueError, match="disjointness"):
        load_split_plan(split_file)


def test_config_requires_ssl_for_remote_db_and_masks_secret() -> None:
    secret_url = "postgresql://u:super_secret_pw@ep-demo.neon.tech/neondb?sslmode=require"
    assert validate_database_url(secret_url) == secret_url
    cfg = Config(database_url=secret_url)
    assert "super_secret_pw" not in repr(cfg)

    with pytest.raises(ConfigError, match="SSL"):
        validate_database_url("postgresql://u:p@ep-demo.neon.tech/neondb")
    with pytest.raises(ConfigError, match="scheme"):
        validate_database_url("http://example.com")
    # Localhost allowed without SSL for unit/local tests
    assert validate_database_url("postgresql://u:p@localhost/testdb").startswith("postgresql://")
    with pytest.raises(ConfigError, match="not set"):
        Config.from_env({}, load_dotenv_file=False, require_db=True)
    # Non-DB commands (require_db=False) ignore unset or unrelated DATABASE_URL values
    assert Config.from_env({"DATABASE_URL": "placeholder"}, load_dotenv_file=False, require_db=False).database_url == ""


def test_downloader_security_and_hash_verification(tmp_path: Path) -> None:
    for bad_name in ("../evil", "a/b", "a\\b", "doc name", ""):
        with pytest.raises(DownloadError):
            validate_doc_name(bad_name)
    assert validate_doc_name("COCACOLA_2021_10K") == "COCACOLA_2021_10K"

    with pytest.raises(DownloadError, match="HTTPS"):
        validate_download_url("http://raw.githubusercontent.com/a/b")
    with pytest.raises(DownloadError, match="allowlist"):
        validate_download_url("https://evil.example/file.pdf")

    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4 sample bytes")
    digest = sha256_file(pdf)
    verify_file_integrity(pdf, digest, require_pdf=True)

    # Wrong hash rejected
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        verify_file_integrity(pdf, "0" * 64, require_pdf=True)

    # Wrong magic header rejected even if hash matches
    not_pdf = tmp_path / "fake.pdf"
    not_pdf.write_bytes(b"<html>not a pdf</html>")
    with pytest.raises(IntegrityError, match="%PDF-"):
        verify_file_integrity(not_pdf, sha256_file(not_pdf), require_pdf=True)

    # Manifest path traversal rejected
    manifest = {
        "jsonl": {"path": "data.jsonl", "sha256": digest},
        "pdfs": [{"path": "../escape.pdf", "sha256": digest}],
    }
    j = tmp_path / "data.jsonl"
    j.write_bytes(b"%PDF-1.4 sample bytes")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IntegrityError, match="escapes"):
        verify_manifest(tmp_path)


def test_pdf_parser_failure_cases(tmp_path: Path) -> None:
    missing = parse_pdf_pages("MISSING", tmp_path / "missing.pdf")
    assert missing.status == "failed"

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    assert parse_pdf_pages("EMPTY", empty).status == "failed"

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4 garbage bytes")
    assert parse_pdf_pages("CORRUPT", corrupt).status == "failed"

    # Password-protected PDFs (where empty user password fails) must fail cleanly
    class _LockedReader:
        is_encrypted = True

        def decrypt(self, password: str) -> int:
            assert password == ""
            return 0

    with patch("filing_rag.pdf_chunker.PdfReader", return_value=_LockedReader()):
        locked = parse_pdf_pages("LOCKED", corrupt)
    assert locked.status == "failed"
    assert locked.error == "PDF is password-protected."


def test_tokenizer_chunking_no_truncation_and_overlap() -> None:
    tok = _WordTokenizer()
    words = [f"term{i}" for i in range(60)]
    page = ParsedPage(doc_name="ACME_2023_10K", page_num=3, text=" ".join(words))
    chunks = chunk_page_tokens(
        page,
        tok,
        max_content_tokens=20,
        overlap_tokens=5,
        max_model_tokens=24,
    )
    assert len(chunks) >= 3
    assert all(ch.page_num == 3 for ch in chunks)
    # Overlap check: end of chunk 0 overlaps start of chunk 1
    assert set(chunks[0].text.split()) & set(chunks[1].text.split())
    max_seen = assert_no_truncated_chunks(chunks, tok, max_model_tokens=24)
    assert max_seen <= 24

    # Oversized chunk explicitly rejected
    bad_chunk = TextChunk("DOC", 1, 0, " ".join(words), 62, "abc")
    with pytest.raises(ValueError, match="Truncated chunk"):
        assert_no_truncated_chunks([bad_chunk], tok, max_model_tokens=24)


def test_evidence_page_alignment_detects_exact_and_shifted() -> None:
    recs = [
        _make_record("q1", "CoA", "D1", 0, "revenue grew 15 percent total"),
        _make_record("q2", "CoA", "D1", 0, "operating margin reached twenty"),
    ]
    pages = {
        "D1": {
            1: "revenue grew 15 percent total consolidated",
            2: "operating margin reached twenty percent",
        }
    }
    res = verify_evidence_page_alignment(recs, pages, threshold=0.6)
    assert res["exact_page_match"] == 1
    assert res["best_match_next_page"] == 1


def test_schema_has_no_hnsw_and_keyword_sql_uses_parameterized_or() -> None:
    ddl = "\n".join(schema_statements(384)).lower()
    assert "vector(384)" in ddl
    assert "hnsw" not in ddl
    assert "ivfflat" not in ddl
    assert "gin (tsv)" in ddl

    sql = KEYWORD_OR_SQL.lower()
    assert "websearch_to_tsquery" not in sql
    assert "' | '" in sql
    assert "%(query)s" in sql

    with pytest.raises(ValueError):
        validate_query_text("")
    with pytest.raises(ValueError):
        validate_query_text("bad\x00query")
    with pytest.raises(ValueError):
        validate_query_text("a" * 2001)

    # Injection string is passed strictly as a bound parameter
    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeCursor:
        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, stmt: str, params: dict[str, Any]) -> None:
            captured.append((stmt, params))

        def fetchall(self) -> list[tuple[str, int, float]]:
            return [("D1", 2, 0.5)]

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    inj = "'; DROP TABLE chunks; --"
    hits = keyword_search_pages(_FakeConn(), inj, top_k=5)
    assert len(hits) == 1
    assert captured[0][1]["query"] == inj
    assert "DROP TABLE" not in captured[0][0]


def test_rrf_math_dedup_and_evaluation_metrics() -> None:
    kw = [
        PageHit("A", 1, 0.9, 1),
        PageHit("A", 1, 0.8, 2),  # duplicate ignored
        PageHit("B", 2, 0.7, 3),
    ]
    vec = [
        PageHit("B", 2, 0.95, 1),
        PageHit("C", 3, 0.85, 2),
    ]
    fused = reciprocal_rank_fusion([kw, vec], k=60, top_k=5)
    # B:2 is rank 2 in deduped kw + rank 1 in vec -> 1/62 + 1/61
    assert (fused[0].doc_name, fused[0].page_num) == ("B", 2)
    assert fused[0].score == pytest.approx((1 / 62) + (1 / 61))
    assert (fused[1].doc_name, fused[1].page_num) == ("A", 1)
    assert fused[1].score == pytest.approx(1 / 61)

    gold = frozenset({("B", 2), ("D", 4)})
    assert recall_at_k(fused, gold, k=5) == pytest.approx(0.5)
    assert mrr_at_k(fused, gold, k=10) == pytest.approx(1.0)
    assert recall_at_k([], gold, k=5) == 0.0
    assert mrr_at_k(fused, frozenset(), k=10) == 0.0

    # Retriever failure recorded as error_count instead of crashing
    rec = _make_record("q1", "Co", "B", 1)

    def _boom(q: str, k: int) -> list[PageHit]:
        raise RuntimeError("db down")

    summary = evaluate_retriever("bad", "tune", [rec], _boom)
    assert summary.error_count == 1
    assert summary.recall_at_5 == 0.0


def test_cli_blocks_unfrozen_test_split_and_missing_db_url(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["eval", "--split", "test"]) == 2
    assert "freeze-confirmed" in capsys.readouterr().out

    with patch.dict("os.environ", {"DATABASE_URL": ""}, clear=False):
        with patch("filing_rag.config.load_dotenv"):
            code = cli_main(["ingest"])
    assert code == 2
    assert "DATABASE_URL" in capsys.readouterr().out

    # Dimension mismatch rejected before SQL write
    with pytest.raises(ValueError, match="384"):
        upsert_chunks_with_embeddings(
            object(),
            [TextChunk("D", 1, 0, "hi", 3, "h")],
            [[0.1, 0.2]],
            expected_dim=384,
        )


def test_upsert_document_and_chunks_commits_atomically() -> None:
    events: list[str] = []

    class _FakeCur:
        def __enter__(self) -> _FakeCur:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, stmt: str, params: object) -> None:
            events.append("doc_execute")

        def executemany(self, stmt: str, params: object) -> None:
            events.append("chunks_executemany")

    class _FakeConn:
        def cursor(self) -> _FakeCur:
            return _FakeCur()

        def commit(self) -> None:
            events.append("commit")

    from filing_rag.pdf_chunker import DocumentParseResult

    doc = DocumentParseResult("D1", 1, (), "ok", None)
    count = upsert_document_and_chunks(
        _FakeConn(),
        doc,
        "a" * 64,
        [TextChunk("D1", 1, 0, "hello", 3, "b" * 64)],
        [[0.0] * 384],
        expected_dim=384,
    )
    assert count == 1
    assert events == ["doc_execute", "chunks_executemany", "commit"]
