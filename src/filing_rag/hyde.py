"""Untrusted HyDE query expansion helper (embedding-only, tool-free, fallback-safe)."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from filing_rag.answers import LLMAPIError, TransportFn, _default_transport, _redact_secret
from filing_rag.config import validate_model_order
from filing_rag.retrievers import validate_query_text
from filing_rag.text_safety import flag_prompt_injection, strip_hidden_chars

HYDE_MODEL = "gemini-3.1-flash-lite"
HYDE_WEIGHT = 0.50
FIN_STMT_BOOST = 0.06
HYDE_TOP_K_POOL = 30
HYDE_MAX_CHARS = 1_500
HYDE_MAX_OUTPUT_TOKENS = 220
HYDE_TIMEOUT_SECONDS = 60

HYDE_SYSTEM_INSTRUCTION = (
    "You write a short hypothetical excerpt (100-140 words) from an SEC 10-K/10-Q/8-K filing "
    "that would contain the answer to the user's financial question. Do not invent specific "
    "real company numbers; use plausible SEC table/section phrasing and placeholder terms like "
    "'[value]'. No tools. Plain text only."
)

_BLOCK_FINISH_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"}
)


@dataclass(frozen=True)
class HyDEResult:
    """Sanitized untrusted HyDE passage for embedding only (never placed in answer prompt/SQL)."""

    text: str
    used: bool
    model: str
    latency_ms: float
    hidden_chars_removed: int = 0
    flagged_rules: tuple[str, ...] = ()
    fallback_reason: str = ""

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return safe metadata excluding raw generated text."""
        return {
            "hyde_used": self.used,
            "hyde_model": self.model,
            "hyde_latency_ms": self.latency_ms,
            "hyde_hidden_chars_removed": self.hidden_chars_removed,
            "hyde_flagged_rules": list(self.flagged_rules),
            "hyde_fallback_reason": self.fallback_reason,
        }


def sanitize_hyde_text(
    raw_text: object, *, max_chars: int = HYDE_MAX_CHARS
) -> tuple[str, int, tuple[str, ...]]:
    """Treat HyDE output as untrusted: type-check, strip hidden chars, cap length, flag rules."""
    if not isinstance(raw_text, str):
        raise ValueError("HyDE output must be a string.")
    cleaned, removed = strip_hidden_chars(raw_text.replace("\x00", " "))
    cleaned = cleaned.strip()
    if not cleaned:
        raise ValueError("HyDE output is empty after sanitization.")
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].strip()
    flags = tuple(flag_prompt_injection(cleaned))
    return cleaned, removed, flags


def generate_hyde_passage(
    question: str,
    api_key: str,
    *,
    model: str = HYDE_MODEL,
    timeout_seconds: int = HYDE_TIMEOUT_SECONDS,
    transport: TransportFn = _default_transport,
) -> HyDEResult:
    """Generate one sanitized HyDE excerpt using tool-free Gemini REST API (raises on failure)."""
    clean_q = validate_query_text(question)
    if not api_key or not api_key.strip():
        raise LLMAPIError("GEMINI_API_KEY is not set.")
    safe_model = validate_model_order((model,))[0]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": HYDE_SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": clean_q}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": HYDE_MAX_OUTPUT_TOKENS,
        },
    }
    # Fixed HTTPS generativelanguage.googleapis.com URL; key in header only.
    req = urllib.request.Request(  # noqa: S310  # nosec B310
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key.strip()},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        status, raw = transport(req, timeout_seconds)
    except Exception as exc:
        raise LLMAPIError(_redact_secret(str(exc), api_key)) from None
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if status != 200:
        raise LLMAPIError(f"HTTP {status} from {safe_model}.", status_code=status)
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Response JSON must be an object.")
        prompt_fb = data.get("promptFeedback")
        if isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
            raise ValueError(f"prompt_blocked:{str(prompt_fb.get('blockReason'))[:60]}")
        cands = data.get("candidates")
        if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
            raise ValueError("Missing candidates in HyDE response.")
        first = cands[0]
        finish_reason = str(first.get("finishReason") or "")
        if finish_reason in _BLOCK_FINISH_REASONS:
            raise ValueError(f"finish_blocked:{finish_reason}")
        parts = first["content"]["parts"]
        if not isinstance(parts, list):
            raise ValueError("Invalid parts in HyDE response.")
        joined = "".join(
            p["text"]
            for p in parts
            if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)
        )
        text, removed, flags = sanitize_hyde_text(joined)
    except Exception as exc:
        raise LLMAPIError(_redact_secret(f"Invalid HyDE output: {exc}", api_key)) from None

    return HyDEResult(
        text=text,
        used=True,
        model=safe_model,
        latency_ms=latency_ms,
        hidden_chars_removed=removed,
        flagged_rules=flags,
        fallback_reason="",
    )


def generate_hyde_passage_safe(
    question: str,
    api_key: str,
    *,
    model: str = HYDE_MODEL,
    timeout_seconds: int = HYDE_TIMEOUT_SECONDS,
    transport: TransportFn = _default_transport,
) -> HyDEResult:
    """Fallback-safe wrapper: returns used=False with redacted reason on any error."""
    if not api_key or not api_key.strip():
        return HyDEResult(
            text="",
            used=False,
            model=model,
            latency_ms=0.0,
            fallback_reason="gemini_api_key_missing",
        )
    try:
        return generate_hyde_passage(
            question,
            api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )
    except Exception as exc:
        reason = _redact_secret(str(exc), api_key)[:120]
        return HyDEResult(
            text="",
            used=False,
            model=model,
            latency_ms=0.0,
            fallback_reason=reason or "hyde_error",
        )
