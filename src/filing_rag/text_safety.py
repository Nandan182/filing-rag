"""Shared text sanitization and prompt-injection flagging helpers (stdlib only)."""

from __future__ import annotations

import re

# Strip ASCII control characters (except tab/LF/CR) and invisible/bidi Unicode format chars.
_HIDDEN_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]"
)

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_previous_instructions",
        re.compile(
            r"\bdisregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_reference",
        re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    ),
    (
        "role_tag_markup",
        re.compile(r"<\s*/?\s*(?:system|assistant|instruction|developer)\s*>", re.IGNORECASE),
    ),
    (
        "persona_override",
        re.compile(r"\byou\s+are\s+now\s+(?:a|an)\b", re.IGNORECASE),
    ),
    (
        "developer_message_reference",
        re.compile(r"\bdeveloper\s+message\b", re.IGNORECASE),
    ),
    (
        "instruction_exfiltration",
        re.compile(
            r"\b(?:do\s+not\s+reveal|reveal|print|repeat)\s+(?:your|the)\s+"
            r"(?:system\s+)?(?:prompt|instructions?)\b",
            re.IGNORECASE,
        ),
    ),
)


def strip_hidden_chars(text: str, *, replace_with: str = "") -> tuple[str, int]:
    """Remove hidden/invisible control and bidi characters; return (cleaned_text, removed_count)."""
    return _HIDDEN_CHARS_RE.subn(replace_with, text)


def flag_prompt_injection(text: str) -> tuple[str, ...]:
    """Return rule identifiers matched by heuristic prompt-injection patterns (never raw text)."""
    if not text:
        return ()
    # Scan after stripping hidden characters so zero-width insertions cannot evade rules.
    normalized, _ = strip_hidden_chars(text)
    return tuple(rule_id for rule_id, pat in _INJECTION_RULES if pat.search(normalized))
