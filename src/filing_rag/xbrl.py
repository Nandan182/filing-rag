"""SEC EDGAR XBRL Company Facts number verifier (stdlib only, cached in data/sec_cache/).

Matches strictly on:
1. Company CIK (resolved via SEC company_tickers.json)
2. Explicit US-GAAP concept mapping
3. Exact unit key ("USD", "USD/shares", "shares", ...)
4. Exact period dates (`start` and `end`, plus duration-day check for annual/quarterly flows)

Never relies on `fy` or `fp` fields to identify a fact's period (those label the filing,
not the comparative period of the reported value). Every checked claim returns one of:
`"match"`, `"mismatch"`, or `"not_checkable"` — never treats unchecked as verified.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from filing_rag.config import ConfigError

ALLOWED_SEC_HOSTS: frozenset[str] = frozenset({"www.sec.gov", "data.sec.gov"})
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
MAX_TICKERS_BYTES = 5 * 1024 * 1024
MAX_COMPANY_FACTS_BYTES = 30 * 1024 * 1024
MIN_SEC_REQUEST_INTERVAL_S = 0.5  # <= 2 req/s (SEC Fair Access max is 10 req/s)

ANNUAL_MIN_DAYS = 350
ANNUAL_MAX_DAYS = 380
QUARTER_MIN_DAYS = 80
QUARTER_MAX_DAYS = 105

# Normalized metric key -> (period_kind, default_unit, ordered_us_gaap_concepts)
METRIC_CONCEPTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "revenue": (
        "duration",
        "USD",
        (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "SalesRevenueGoodsNet",
            "TotalRevenuesAndOtherIncome",
            "RevenuesNetOfInterestExpense",
        ),
    ),
    "net_income": ("duration", "USD", ("NetIncomeLoss", "ProfitLoss")),
    "operating_income": ("duration", "USD", ("OperatingIncomeLoss",)),
    "gross_profit": ("duration", "USD", ("GrossProfit",)),
    "cost_of_revenue": (
        "duration",
        "USD",
        ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    ),
    "rd_expense": ("duration", "USD", ("ResearchAndDevelopmentExpense",)),
    "operating_cash_flow": (
        "duration",
        "USD",
        ("NetCashProvidedByUsedInOperatingActivities",),
    ),
    "capex": (
        "duration",
        "USD",
        ("PaymentsToAcquirePropertyPlantAndEquipment",),
    ),
    "eps_diluted": ("duration", "USD/shares", ("EarningsPerShareDiluted",)),
    "eps_basic": ("duration", "USD/shares", ("EarningsPerShareBasic",)),
    "shares_diluted": (
        "duration",
        "shares",
        ("WeightedAverageNumberOfDilutedSharesOutstanding",),
    ),
    "total_assets": ("instant", "USD", ("Assets",)),
    "total_liabilities": ("instant", "USD", ("Liabilities",)),
    "stockholders_equity": (
        "instant",
        "USD",
        (
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ),
    ),
    "cash_and_equivalents": (
        "instant",
        "USD",
        (
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        ),
    ),
    "long_term_debt": ("instant", "USD", ("LongTermDebtNoncurrent", "LongTermDebt")),
}

# Known company slug -> primary ticker for exact resolution against SEC company_tickers.json.
SLUG_TO_TICKER: dict[str, str] = {
    "3m": "MMM",
    "adobe": "ADBE",
    "aes": "AES",
    "amazon": "AMZN",
    "amcor": "AMCR",
    "amd": "AMD",
    "americanexpress": "AXP",
    "americanwaterworks": "AWK",
    "bestbuy": "BBY",
    "block": "XYZ",
    "boeing": "BA",
    "cocacola": "KO",
    "corning": "GLW",
    "costco": "COST",
    "cvshealth": "CVS",
    "footlocker": "FL",
    "generalmills": "GIS",
    "johnsonjohnson": "JNJ",
    "jpmorgan": "JPM",
    "kraftheinz": "KHC",
    "lockheedmartin": "LMT",
    "mgmresorts": "MGM",
    "microsoft": "MSFT",
    "netflix": "NFLX",
    "nike": "NKE",
    "paypal": "PYPL",
    "pepsico": "PEP",
    "pfizer": "PFE",
    "ultabeauty": "ULTA",
    "verizon": "VZ",
    "walmart": "WMT",
}

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class SECAPIError(RuntimeError):
    """Raised when a SEC EDGAR API request fails or violates fair-access rules."""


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


def validate_sec_user_agent(user_agent: str) -> str:
    """Require a compliant SEC Fair Access User-Agent (app name + contact email)."""
    cleaned = user_agent.strip()
    if not cleaned or "@" not in cleaned or " " not in cleaned:
        raise ConfigError(
            "SEC_USER_AGENT must identify the app and a contact email (e.g. 'AppName email@domain')."
        )
    if "\r" in cleaned or "\n" in cleaned:
        raise ConfigError("SEC_USER_AGENT must not contain newlines.")
    return cleaned


def validate_sec_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise SECAPIError(f"Only HTTPS SEC URLs are allowed: {url}")
    if (parsed.hostname or "").lower() not in ALLOWED_SEC_HOSTS:
        raise SECAPIError(f"Host not in SEC allowlist: {parsed.hostname}")
    return url


def _parse_iso_date(value: object) -> date | None:
    if not isinstance(value, str) or not _ISO_DATE_RE.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


@dataclass(frozen=True)
class XBRLClaim:
    """A single numeric financial claim to check against SEC XBRL Company Facts."""

    company: str  # slug or ticker (e.g. "microsoft", "MSFT", "amd")
    metric: str  # key in METRIC_CONCEPTS (e.g. "revenue", "total_assets")
    value: float  # value expressed in `unit` (e.g. 211915000000.0 for $211.915B in USD)
    unit: str  # exact SEC unit key (e.g. "USD", "USD/shares", "shares")
    period_kind: str  # "annual" | "quarterly" | "instant"
    period_end: str | None = None  # exact ISO date YYYY-MM-DD (preferred)
    period_start: str | None = None  # exact ISO date YYYY-MM-DD for duration facts
    period_year: int | None = None  # fallback only when exact dates absent (matches end.year)


@dataclass(frozen=True)
class XBRLCheckResult:
    """Explicit outcome: 'match', 'mismatch', or 'not_checkable' (never defaults to match)."""

    status: str  # "match" | "mismatch" | "not_checkable"
    reason: str
    company: str
    cik: str | None
    metric: str
    concept: str | None
    unit: str
    claimed_value: float
    sec_value: float | None
    period_start: str | None
    period_end: str | None
    filed_date: str | None
    form: str | None
    rel_diff: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "company": self.company,
            "cik": self.cik,
            "metric": self.metric,
            "concept": self.concept,
            "unit": self.unit,
            "claimed_value": self.claimed_value,
            "sec_value": self.sec_value,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "filed_date": self.filed_date,
            "form": self.form,
            "rel_diff": round(self.rel_diff, 6) if self.rel_diff is not None else None,
        }


class SECCompanyFactsClient:
    """Rate-limited, host-allowlisted, disk-cached SEC EDGAR Company Facts client."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        *,
        min_interval_seconds: float = MIN_SEC_REQUEST_INTERVAL_S,
        timeout_seconds: int = 30,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        transport: Callable[[urllib.request.Request, int], tuple[int, bytes]] | None = None,
    ) -> None:
        self._user_agent = validate_sec_user_agent(user_agent)
        self.cache_dir = Path(cache_dir)
        self.min_interval_seconds = max(0.1, float(min_interval_seconds))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self._clock = clock
        self._sleeper = sleeper
        self._last_request_at: float | None = None
        self._transport = transport or self._default_transport

    def _default_transport(
        self, request: urllib.request.Request, timeout: int
    ) -> tuple[int, bytes]:
        opener = urllib.request.build_opener(_NoRedirectHandler())
        try:
            # HTTPS host allowlist enforced in validate_sec_url(); redirects disabled.
            with opener.open(request, timeout=timeout) as resp:  # nosec B310
                status = int(resp.getcode())
                raw = resp.read(MAX_COMPANY_FACTS_BYTES + 1)
                if len(raw) > MAX_COMPANY_FACTS_BYTES:
                    raise SECAPIError("SEC response exceeded max allowed bytes.")
                return status, raw
        except urllib.error.HTTPError as exc:
            raise SECAPIError(f"SEC API returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SECAPIError(f"SEC network error: {type(exc).__name__}") from exc

    def _respect_rate_limit(self) -> None:
        now = self._clock()
        if self._last_request_at is not None:
            elapsed = now - self._last_request_at
            if elapsed < self.min_interval_seconds:
                self._sleeper(self.min_interval_seconds - elapsed)
        self._last_request_at = self._clock()

    def _fetch_json_cached(
        self,
        url: str,
        cache_path: Path,
        *,
        max_bytes: int,
        refresh: bool = False,
    ) -> dict[str, Any]:
        validate_sec_url(url)
        if not refresh and cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

        self._respect_rate_limit()
        # HTTPS host allowlist enforced by validate_sec_url(url) above.
        req = urllib.request.Request(  # noqa: S310  # nosec B310
            url,
            headers={
                "User-Agent": self._user_agent,
                "Accept": "application/json",
            },
            method="GET",
        )
        status, data = self._transport(req, self.timeout_seconds)
        if status != 200:
            raise SECAPIError(f"SEC API returned HTTP {status}.")
        if len(data) > max_bytes:
            raise SECAPIError(f"SEC JSON exceeded cap ({len(data)} > {max_bytes}).")
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise SECAPIError("Unexpected non-object JSON from SEC API.")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(data)
        return parsed

    def get_company_tickers(self, *, refresh: bool = False) -> dict[str, Any]:
        return self._fetch_json_cached(
            SEC_TICKERS_URL,
            self.cache_dir / "company_tickers.json",
            max_bytes=MAX_TICKERS_BYTES,
            refresh=refresh,
        )

    def resolve_cik(self, company: str, *, refresh: bool = False) -> str | None:
        raw = company.strip()
        if not raw:
            return None
        if raw.isdigit() and 1 <= len(raw) <= 10:
            return raw.zfill(10)

        slug = re.sub(r"[^a-z0-9]", "", raw.lower())
        target_ticker = SLUG_TO_TICKER.get(slug, raw.upper())
        tickers_data = self.get_company_tickers(refresh=refresh)

        # 1. Exact ticker match (direct or via SLUG_TO_TICKER).
        for entry in tickers_data.values():
            if not isinstance(entry, dict):
                continue
            tk = str(entry.get("ticker", "")).strip().upper()
            if tk == target_ticker:
                cik_int = entry.get("cik_str")
                if isinstance(cik_int, int) and cik_int > 0:
                    return str(cik_int).zfill(10)

        # 2. Exact normalized SEC legal title match (e.g. "MGM Resorts International").
        for entry in tickers_data.values():
            if not isinstance(entry, dict):
                continue
            title_slug = re.sub(r"[^a-z0-9]", "", str(entry.get("title", "")).lower())
            if title_slug and title_slug == slug:
                cik_int = entry.get("cik_str")
                if isinstance(cik_int, int) and cik_int > 0:
                    return str(cik_int).zfill(10)
        return None

    def get_company_facts(self, cik: str, *, refresh: bool = False) -> dict[str, Any]:
        if not (isinstance(cik, str) and cik.isdigit() and len(cik) == 10):
            raise ValueError("CIK must be a 10-digit numeric string.")
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        return self._fetch_json_cached(
            url,
            self.cache_dir / f"CIK{cik}.json",
            max_bytes=MAX_COMPANY_FACTS_BYTES,
            refresh=refresh,
        )


def _select_matching_fact(
    facts_root: dict[str, Any],
    concepts: Sequence[str],
    unit: str,
    *,
    period_kind: str,
    period_start: str | None,
    period_end: str | None,
    period_year: int | None,
) -> tuple[str, dict[str, Any]] | tuple[None, str]:
    """Find a unique fact matching concept, exact unit, and exact period dates (never uses fy/fp)."""
    us_gaap = facts_root.get("facts", {}).get("us-gaap", {})
    if not isinstance(us_gaap, dict):
        return None, "missing_us_gaap_section"

    if period_kind not in ("annual", "quarterly", "instant"):
        return None, "invalid_period_kind"

    if period_end is not None and _parse_iso_date(period_end) is None:
        return None, "invalid_period_end_date"
    if period_start is not None and _parse_iso_date(period_start) is None:
        return None, "invalid_period_start_date"
    if period_end is None and period_year is None:
        return None, "missing_period_selector"

    for concept in concepts:
        c_node = us_gaap.get(concept)
        if not isinstance(c_node, dict):
            continue
        units = c_node.get("units", {})
        if not isinstance(units, dict) or unit not in units:
            continue
        entries = units[unit]
        if not isinstance(entries, list):
            continue

        # Deduplicate strictly by (start, end), keeping latest filed date (never inspecting fy/fp!).
        by_period: dict[tuple[str | None, str], dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            val = entry.get("val")
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            end_str = entry.get("end")
            end_dt = _parse_iso_date(end_str)
            if end_dt is None:
                continue
            start_raw = entry.get("start")
            start_dt = _parse_iso_date(start_raw) if start_raw is not None else None

            # Enforce exact duration vs instant semantics.
            if period_kind == "instant":
                if start_raw is not None:
                    continue
                if period_start is not None:
                    continue
                start_key: str | None = None
            else:
                if start_dt is None:
                    continue
                days = (end_dt - start_dt).days
                if period_kind == "annual" and not (ANNUAL_MIN_DAYS <= days <= ANNUAL_MAX_DAYS):
                    continue
                if period_kind == "quarterly" and not (
                    QUARTER_MIN_DAYS <= days <= QUARTER_MAX_DAYS
                ):
                    continue
                if period_start is not None and start_raw != period_start:
                    continue
                start_key = str(start_raw)

            if period_end is not None and end_str != period_end:
                continue
            if period_end is None and period_year is not None and end_dt.year != period_year:
                continue

            pkey = (start_key, str(end_str))
            filed = str(entry.get("filed") or "")
            prev = by_period.get(pkey)
            if prev is None or filed >= str(prev.get("filed") or ""):
                by_period[pkey] = entry

        if len(by_period) == 1:
            return concept, next(iter(by_period.values()))
        if len(by_period) > 1:
            return None, "ambiguous_period_dates"

    return None, "no_matching_concept_unit_or_period"


def verify_claim_against_facts(
    claim: XBRLClaim,
    company_facts: dict[str, Any],
    *,
    cik: str | None = None,
    rel_tol: float = 0.01,
) -> XBRLCheckResult:
    """Verify one XBRLClaim against a SEC companyfacts JSON dict (never relies on fy/fp)."""
    if claim.metric not in METRIC_CONCEPTS:
        return XBRLCheckResult(
            status="not_checkable",
            reason=f"unmapped_metric:{claim.metric}",
            company=claim.company,
            cik=cik,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )

    expected_shape, expected_unit, concepts = METRIC_CONCEPTS[claim.metric]
    if claim.unit != expected_unit:
        return XBRLCheckResult(
            status="not_checkable",
            reason=f"unit_mismatch:expected_{expected_unit}_got_{claim.unit}",
            company=claim.company,
            cik=cik,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )
    if expected_shape == "instant" and claim.period_kind != "instant":
        return XBRLCheckResult(
            status="not_checkable",
            reason="period_kind_mismatch:expected_instant",
            company=claim.company,
            cik=cik,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )
    if expected_shape == "duration" and claim.period_kind not in ("annual", "quarterly"):
        return XBRLCheckResult(
            status="not_checkable",
            reason="period_kind_mismatch:expected_duration",
            company=claim.company,
            cik=cik,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )

    matched_concept, payload = _select_matching_fact(
        company_facts,
        concepts,
        claim.unit,
        period_kind=claim.period_kind,
        period_start=claim.period_start,
        period_end=claim.period_end,
        period_year=claim.period_year,
    )
    if matched_concept is None:
        return XBRLCheckResult(
            status="not_checkable",
            reason=str(payload),
            company=claim.company,
            cik=cik,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )

    if not isinstance(payload, dict):
        return XBRLCheckResult(
            status="not_checkable",
            reason="invalid_fact_payload",
            company=claim.company,
            cik=cik,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )
    entry = payload
    sec_val = float(entry["val"])
    if abs(sec_val) == 0.0:
        rel_diff = 0.0 if abs(claim.value) <= 1e-6 else float("inf")
        is_match = abs(claim.value) <= 1e-6
    else:
        rel_diff = abs(claim.value - sec_val) / abs(sec_val)
        is_match = rel_diff <= rel_tol or (
            claim.unit == "USD/shares"
            and abs(sec_val) >= 0.50
            and abs(claim.value - sec_val) <= 0.005
        )

    return XBRLCheckResult(
        status="match" if is_match else "mismatch",
        reason="within_tolerance" if is_match else "value_differs_beyond_tolerance",
        company=claim.company,
        cik=cik,
        metric=claim.metric,
        concept=matched_concept,
        unit=claim.unit,
        claimed_value=claim.value,
        sec_value=sec_val,
        period_start=str(entry["start"]) if entry.get("start") is not None else None,
        period_end=str(entry["end"]),
        filed_date=str(entry.get("filed") or "") or None,
        form=str(entry.get("form") or "") or None,
        rel_diff=rel_diff,
    )


def verify_claim_live(
    claim: XBRLClaim,
    client: SECCompanyFactsClient,
    *,
    rel_tol: float = 0.01,
    refresh: bool = False,
) -> XBRLCheckResult:
    """Resolve CIK, fetch/load cached company facts, and verify claim (errors -> not_checkable)."""
    try:
        cik = client.resolve_cik(claim.company, refresh=refresh)
        if cik is None:
            return XBRLCheckResult(
                status="not_checkable",
                reason="company_cik_not_found",
                company=claim.company,
                cik=None,
                metric=claim.metric,
                concept=None,
                unit=claim.unit,
                claimed_value=claim.value,
                sec_value=None,
                period_start=claim.period_start,
                period_end=claim.period_end,
                filed_date=None,
                form=None,
                rel_diff=None,
            )
        facts = client.get_company_facts(cik, refresh=refresh)
    except (SECAPIError, json.JSONDecodeError, OSError, ValueError) as exc:
        return XBRLCheckResult(
            status="not_checkable",
            reason=f"sec_fetch_error:{type(exc).__name__}",
            company=claim.company,
            cik=None,
            metric=claim.metric,
            concept=None,
            unit=claim.unit,
            claimed_value=claim.value,
            sec_value=None,
            period_start=claim.period_start,
            period_end=claim.period_end,
            filed_date=None,
            form=None,
            rel_diff=None,
        )
    return verify_claim_against_facts(claim, facts, cik=cik, rel_tol=rel_tol)
