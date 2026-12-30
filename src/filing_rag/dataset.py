"""FinanceBench JSONL loading, 0->1 page conversion, and company-grouped splitting."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filing_rag.config import DEFAULT_SEED, DEFAULT_TARGET_TUNE, MAX_JSONL_BYTES


@dataclass(frozen=True)
class EvidenceItem:
    """Single gold evidence reference normalized to 1-based PDF page numbering."""

    doc_name: str
    page_num_zero_based: int
    page_num: int  # 1-based PDF page number
    evidence_text: str


@dataclass(frozen=True)
class QuestionRecord:
    """Single FinanceBench evaluation question."""

    financebench_id: str
    company: str
    doc_name: str
    question: str
    evidence: tuple[EvidenceItem, ...]
    answer: str = ""

    @property
    def gold_pages(self) -> frozenset[tuple[str, int]]:
        return frozenset((ev.doc_name, ev.page_num) for ev in self.evidence)


@dataclass(frozen=True)
class SplitPlan:
    """Company-grouped split metadata (contains IDs and company keys only — no text)."""

    seed: int
    target_tune: int
    tune_companies: tuple[str, ...]
    test_companies: tuple[str, ...]
    tune_ids: tuple[str, ...]
    test_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "split_strategy": "company_grouped_disjoint_all_docs_searchable",
            "target_tune": self.target_tune,
            "tune_question_count": len(self.tune_ids),
            "test_question_count": len(self.test_ids),
            "tune_company_count": len(self.tune_companies),
            "test_company_count": len(self.test_companies),
            "tune_companies": list(self.tune_companies),
            "test_companies": list(self.test_companies),
            "tune_ids": list(self.tune_ids),
            "test_ids": list(self.test_ids),
        }


def evidence_page_to_one_based(page_num_zero_based: int) -> int:
    """Convert FinanceBench 0-indexed evidence_page_num to 1-based PDF page numbering."""
    if isinstance(page_num_zero_based, bool) or not isinstance(page_num_zero_based, int):
        raise ValueError("evidence_page_num must be an integer.")
    if page_num_zero_based < 0:
        raise ValueError(f"evidence_page_num must be >= 0, got {page_num_zero_based}.")
    return page_num_zero_based + 1


def normalize_company_key(company: str) -> str:
    """Canonicalize company name so capitalization/spacing cannot leak across splits."""
    key = " ".join(company.strip().lower().split())
    if not key:
        raise ValueError("company must not be empty.")
    return key


def load_financebench_jsonl(path: Path) -> list[QuestionRecord]:
    """Load FinanceBench JSONL strictly as untrusted data with size checks."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    size = path.stat().st_size
    if size > MAX_JSONL_BYTES:
        raise ValueError(f"JSONL exceeds maximum allowed size ({size} > {MAX_JSONL_BYTES}).")

    records: list[QuestionRecord] = []
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: expected JSON object.")

        fb_id = str(obj["financebench_id"]).strip()
        if not fb_id or fb_id in seen_ids:
            raise ValueError(f"Line {line_no}: empty or duplicate financebench_id.")
        seen_ids.add(fb_id)

        company = str(obj["company"]).strip()
        doc_name = str(obj["doc_name"]).strip()
        question = str(obj["question"]).strip()
        if not company or not doc_name or not question:
            raise ValueError(f"Line {line_no}: missing required field.")

        ev_raw = obj.get("evidence")
        if not isinstance(ev_raw, list) or not ev_raw:
            raise ValueError(f"Line {line_no}: evidence must be a non-empty list.")

        ev_items: list[EvidenceItem] = []
        for ev in ev_raw:
            if not isinstance(ev, dict):
                raise ValueError(f"Line {line_no}: evidence item must be an object.")
            ev_doc = str(ev.get("doc_name") or doc_name).strip()
            page_zero = ev.get("evidence_page_num")
            page_one = evidence_page_to_one_based(page_zero)  # type: ignore[arg-type]
            ev_text = str(ev.get("evidence_text") or "")
            ev_items.append(
                EvidenceItem(
                    doc_name=ev_doc,
                    page_num_zero_based=page_zero,  # type: ignore[arg-type]
                    page_num=page_one,
                    evidence_text=ev_text,
                )
            )
        records.append(
            QuestionRecord(
                financebench_id=fb_id,
                company=company,
                doc_name=doc_name,
                question=question,
                evidence=tuple(ev_items),
                answer=str(obj.get("answer") or "").strip(),
            )
        )
    return records


def required_pdf_doc_names(records: Sequence[QuestionRecord]) -> list[str]:
    """Return sorted unique PDF base names referenced by questions and evidence."""
    names: set[str] = set()
    for rec in records:
        names.add(rec.doc_name)
        for ev in rec.evidence:
            names.add(ev.doc_name)
    return sorted(names)


def build_company_split(
    records: Sequence[QuestionRecord],
    *,
    target_tune: int = DEFAULT_TARGET_TUNE,
    seed: int = DEFAULT_SEED,
) -> SplitPlan:
    """Split questions strictly by company into ~target_tune tuning and remaining test.

    Guarantees:
    - No company appears in both splits.
    - Deterministic for a fixed seed.
    - Uses subset-sum DP over seed-shuffled companies to hit closest possible count to target_tune.
    """
    if len(records) < 2:
        raise ValueError("Need at least 2 questions to build a split.")
    if target_tune <= 0 or target_tune >= len(records):
        raise ValueError("target_tune must be strictly between 0 and len(records).")

    by_company: dict[str, list[QuestionRecord]] = defaultdict(list)
    for rec in records:
        by_company[normalize_company_key(rec.company)].append(rec)

    if len(by_company) < 2:
        raise ValueError("Need at least 2 distinct companies to build a company-grouped split.")

    companies = sorted(by_company.keys())
    # Deterministic non-cryptographic dataset split.
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    rng.shuffle(companies)

    # Subset-sum DP tracking one deterministic company list per reachable tune total.
    reachable: dict[int, list[str]] = {0: []}
    for comp in companies:
        weight = len(by_company[comp])
        updates: dict[int, list[str]] = {}
        for current_sum, chosen in reachable.items():
            nxt = current_sum + weight
            if nxt >= len(records) or nxt in reachable or nxt in updates:
                continue
            updates[nxt] = [*chosen, comp]
        reachable.update(updates)

    valid_sums = [s for s in reachable if s > 0]
    best_sum = min(valid_sums, key=lambda s: (abs(s - target_tune), s))
    tune_set = set(reachable[best_sum])

    tune_companies = tuple(sorted(tune_set))
    test_companies = tuple(sorted(c for c in companies if c not in tune_set))

    # Double-check disjointness invariant.
    if set(tune_companies) & set(test_companies):
        raise RuntimeError("Company overlap detected between tune and test splits.")

    tune_ids = tuple(sorted(rec.financebench_id for c in tune_companies for rec in by_company[c]))
    test_ids = tuple(sorted(rec.financebench_id for c in test_companies for rec in by_company[c]))
    return SplitPlan(
        seed=seed,
        target_tune=target_tune,
        tune_companies=tune_companies,
        test_companies=test_companies,
        tune_ids=tune_ids,
        test_ids=test_ids,
    )


def save_split_plan(plan: SplitPlan, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_split_plan(path: Path) -> SplitPlan:
    obj = json.loads(path.read_text(encoding="utf-8"))
    tune_c = tuple(obj["tune_companies"])
    test_c = tuple(obj["test_companies"])
    if set(tune_c) & set(test_c):
        raise ValueError("Loaded split file violates company disjointness.")
    tune_ids = tuple(obj["tune_ids"])
    test_ids = tuple(obj["test_ids"])
    if set(tune_ids) & set(test_ids):
        raise ValueError("Loaded split file has overlapping question IDs.")
    return SplitPlan(
        seed=int(obj["seed"]),
        target_tune=int(obj["target_tune"]),
        tune_companies=tune_c,
        test_companies=test_c,
        tune_ids=tune_ids,
        test_ids=test_ids,
    )
