"""Safe HTTPS downloader with host allowlist, size caps, PDF magic check, and SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from filing_rag.config import (
    DEFAULT_FINANCEBENCH_REPO,
    MAX_JSONL_BYTES,
    MAX_PDF_BYTES,
    MAX_TOTAL_DOWNLOAD_BYTES,
)
from filing_rag.dataset import load_financebench_jsonl, required_pdf_doc_names

ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset({"raw.githubusercontent.com"})
_SAFE_DOC_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_USER_AGENT = "filing-rag/0.1"


class DownloadError(RuntimeError):
    """Raised when downloading or validating dataset files fails."""


class IntegrityError(ValueError):
    """Raised when a file fails SHA-256 or format verification."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def validate_doc_name(doc_name: str) -> str:
    """Reject path traversal or unexpected characters in PDF identifiers."""
    cleaned = doc_name.strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise DownloadError(f"Unsafe document name: {doc_name!r}")
    if not _SAFE_DOC_NAME_RE.fullmatch(cleaned):
        raise DownloadError(f"Invalid characters in document name: {doc_name!r}")
    return cleaned


def validate_download_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise DownloadError(f"Only HTTPS download URLs are allowed: {url}")
    if (parsed.hostname or "").lower() not in ALLOWED_DOWNLOAD_HOSTS:
        raise DownloadError(f"Host not in allowlist: {parsed.hostname}")
    return url


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pdf_header(path: Path) -> None:
    with path.open("rb") as fh:
        header = fh.read(5)
    if header != b"%PDF-":
        raise IntegrityError(f"File does not start with %PDF- magic header: {path.name}")


def verify_file_integrity(path: Path, expected_sha256: str, *, require_pdf: bool = False) -> None:
    if not _SHA256_RE.fullmatch(expected_sha256):
        raise IntegrityError(f"Invalid expected SHA-256 format for {path.name}")
    if not path.is_file():
        raise IntegrityError(f"Missing expected file: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise IntegrityError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )
    if require_pdf:
        verify_pdf_header(path)


def _fetch_to_file(
    url: str,
    dest: Path,
    *,
    max_bytes: int,
    timeout: int = 60,
    require_pdf: bool = False,
) -> tuple[int, str]:
    validate_download_url(url)
    # HTTPS allowlist enforced by validate_download_url(url) above.
    req = urllib.request.Request(  # noqa: S310  # nosec B310
        url, headers={"User-Agent": _USER_AGENT}, method="GET"
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()
    total = 0

    try:
        # HTTPS allowlist enforced by validate_download_url(url) above.
        with opener.open(req, timeout=timeout) as resp:  # nosec B310
            status = int(resp.getcode())
            if status != 200:
                raise DownloadError(f"Unexpected HTTP {status} for {url}")
            with tmp.open("wb") as out:
                first_chunk = True
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    if first_chunk and require_pdf and not chunk.startswith(b"%PDF-"):
                        raise IntegrityError(f"Response is not a PDF (%PDF- missing): {dest.name}")
                    first_chunk = False
                    total += len(chunk)
                    if total > max_bytes:
                        raise DownloadError(
                            f"Download exceeded per-file cap ({max_bytes} bytes): {dest.name}"
                        )
                    out.write(chunk)
                    digest.update(chunk)
        if total == 0:
            raise IntegrityError(f"Empty download received for {dest.name}")
        tmp.replace(dest)
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise DownloadError(f"HTTP {exc.code} while downloading {dest.name}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise DownloadError(f"Network error while downloading {dest.name}") from exc
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return total, digest.hexdigest()


def resolve_latest_commit_sha(repo: str = DEFAULT_FINANCEBENCH_REPO) -> str:
    """Resolve the exact main-branch commit SHA via GitHub API for pinned downloads."""
    url = f"https://api.github.com/repos/{repo}/commits/main"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"},
        method="GET",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    # Fixed HTTPS api.github.com URL.
    with opener.open(req, timeout=20) as resp:  # nosec B310
        data = json.loads(resp.read(1024 * 1024).decode("utf-8"))
    sha = str(data.get("sha", "")).strip().lower()
    if not _SHA_RE.fullmatch(sha):
        raise DownloadError(f"Invalid commit SHA received from GitHub API: {sha!r}")
    return sha


def verify_manifest(data_dir: Path) -> dict[str, Any]:
    """Verify every file recorded in data/manifest.json against its SHA-256 hash."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    jsonl_meta = manifest["jsonl"]
    verify_file_integrity(data_dir / jsonl_meta["path"], jsonl_meta["sha256"], require_pdf=False)

    for pdf_meta in manifest["pdfs"]:
        pdf_path = (data_dir / pdf_meta["path"]).resolve()
        if not pdf_path.is_relative_to(data_dir.resolve()):
            raise IntegrityError(f"Manifest path escapes data_dir: {pdf_meta['path']}")
        verify_file_integrity(pdf_path, pdf_meta["sha256"], require_pdf=True)
    return manifest


def download_financebench(
    data_dir: Path,
    *,
    commit_sha: str | None = None,
    max_total_bytes: int = MAX_TOTAL_DOWNLOAD_BYTES,
) -> dict[str, Any]:
    """Download FinanceBench open-source JSONL and only its referenced PDFs (with manifest)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"

    if manifest_path.is_file():
        return verify_manifest(data_dir)

    pinned_sha = commit_sha or resolve_latest_commit_sha()
    if not _SHA_RE.fullmatch(pinned_sha):
        raise DownloadError(f"commit_sha must be a 40-char lowercase hex SHA: {pinned_sha!r}")

    base_url = f"https://raw.githubusercontent.com/{DEFAULT_FINANCEBENCH_REPO}/{pinned_sha}"
    jsonl_rel = "financebench_open_source.jsonl"
    jsonl_path = data_dir / jsonl_rel
    jsonl_bytes, jsonl_sha = _fetch_to_file(
        f"{base_url}/data/{jsonl_rel}",
        jsonl_path,
        max_bytes=MAX_JSONL_BYTES,
        require_pdf=False,
    )

    records = load_financebench_jsonl(jsonl_path)
    doc_names = required_pdf_doc_names(records)
    total_bytes = jsonl_bytes
    pdf_entries: list[dict[str, Any]] = []
    pdfs_dir = data_dir / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)

    for doc_name in doc_names:
        safe_name = validate_doc_name(doc_name)
        filename = f"{safe_name}.pdf"
        dest = pdfs_dir / filename
        size, digest = _fetch_to_file(
            f"{base_url}/pdfs/{filename}",
            dest,
            max_bytes=MAX_PDF_BYTES,
            require_pdf=True,
        )
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise DownloadError(
                f"Total download exceeded cap ({total_bytes} > {max_total_bytes} bytes)."
            )
        pdf_entries.append(
            {
                "doc_name": safe_name,
                "path": f"pdfs/{filename}",
                "size_bytes": size,
                "sha256": digest,
            }
        )

    manifest: dict[str, Any] = {
        "source_repo": DEFAULT_FINANCEBENCH_REPO,
        "commit_sha": pinned_sha,
        "license": "cc-by-nc-4.0 (per Hugging Face PatronusAI/financebench card)",
        "question_count": len(records),
        "pdf_count": len(pdf_entries),
        "total_bytes": total_bytes,
        "jsonl": {
            "path": jsonl_rel,
            "size_bytes": jsonl_bytes,
            "sha256": jsonl_sha,
        },
        "pdfs": pdf_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
