"""Shared Odds API client with monthly budget + sports-list caching.

The Odds API free (Starter) plan is 500 credits **per month**, not per day:
https://the-odds-api.com/#get-access

Pulling every discovered tennis tournament key each morning can exhaust the
whole month in one run. This client:

- tracks local monthly usage and honors x-requests-remaining
- applies a soft daily cap so one bad day cannot burn the month
- caches GET /sports for multiple days
- exposes helpers to pick a tiny set of active tennis keys
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

from config import settings
from src.utils import redact_secrets

UTC = timezone.utc


@dataclass
class OddsApiResponse:
    ok: bool
    status_code: int
    payload: Any
    remaining: int | None
    used: int | None
    skipped: str | None = None
    error: str | None = None


def _budget_path() -> Path:
    return settings.logs_dir / "odds_api_budget.json"


def _sports_cache_path() -> Path:
    return settings.data_dir / "odds_sports_cache.json"


def _utc_month() -> str:
    return datetime.now(UTC).strftime("%Y-%m")


def _utc_day() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _parse_int_header(response: requests.Response, *names: str) -> int | None:
    for name in names:
        raw = response.headers.get(name)
        if raw is None:
            continue
        try:
            return int(str(raw).strip())
        except (TypeError, ValueError):
            continue
    return None


class OddsApiClient:
    def __init__(
        self,
        *,
        monthly_budget: int | None = None,
        daily_soft_cap: int | None = None,
        reserve_for_settle: int | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = settings.odds_api_key
        self.base = settings.odds_api_base.rstrip("/")
        # Prefer new monthly setting; fall back to legacy odds_daily_budget name.
        default_monthly = getattr(settings, "odds_monthly_budget", None)
        if default_monthly is None:
            default_monthly = getattr(settings, "odds_daily_budget", 480)
        self.monthly_budget = max(
            1,
            int(monthly_budget if monthly_budget is not None else default_monthly),
        )
        self.daily_soft_cap = max(
            1,
            int(
                daily_soft_cap
                if daily_soft_cap is not None
                else getattr(settings, "odds_daily_soft_cap", 12)
            ),
        )
        self.reserve_for_settle = max(
            0,
            int(
                reserve_for_settle
                if reserve_for_settle is not None
                else getattr(settings, "odds_reserve_for_settle", 60)
            ),
        )
        self.session = session or requests.Session()
        self._budget = self._load_budget()

    def _load_budget(self) -> dict[str, Any]:
        data = _load_json(_budget_path())
        month = _utc_month()
        day = _utc_day()
        if str(data.get("month_utc") or "") != month:
            return {
                "month_utc": month,
                "day_utc": day,
                "requests_month": 0,
                "requests_day": 0,
                # legacy field kept for older dashboards/scripts
                "requests": 0,
                "remaining": None,
                "used": None,
                "updated_at_utc": datetime.now(UTC).isoformat(),
            }
        if str(data.get("day_utc") or "") != day:
            data["day_utc"] = day
            data["requests_day"] = 0
        # Migrate older daily-only files.
        if "requests_month" not in data and "requests" in data:
            data["requests_month"] = int(data.get("requests") or 0)
        if "requests_day" not in data:
            data["requests_day"] = int(data.get("requests") or 0) if str(data.get("day_utc")) == day else 0
        return data

    def _persist_budget(self) -> None:
        self._budget["updated_at_utc"] = datetime.now(UTC).isoformat()
        self._budget["requests"] = int(self._budget.get("requests_month") or 0)
        _save_json(_budget_path(), self._budget)

    @property
    def local_requests_month(self) -> int:
        return int(self._budget.get("requests_month") or 0)

    @property
    def local_requests_day(self) -> int:
        return int(self._budget.get("requests_day") or 0)

    @property
    def remaining(self) -> int | None:
        value = self._budget.get("remaining")
        return int(value) if value is not None else None

    def requests_left_for(self, purpose: str = "odds") -> int:
        """How many calls we still allow locally (before hitting the API)."""
        left_month = self.monthly_budget - self.local_requests_month
        left_day = self.daily_soft_cap - self.local_requests_day
        remaining_budget = min(left_month, left_day)
        if purpose == "odds":
            # Keep settle headroom inside the monthly budget.
            remaining_budget = min(
                remaining_budget,
                (self.monthly_budget - self.reserve_for_settle) - self.local_requests_month,
            )
        if self.remaining is not None:
            remaining_budget = min(remaining_budget, self.remaining)
        return max(0, int(remaining_budget))

    def can_request(self, purpose: str = "odds", need: int = 1) -> bool:
        return self.requests_left_for(purpose) >= max(1, need)

    def get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        purpose: str = "odds",
        timeout: int = 30,
    ) -> OddsApiResponse:
        if not self.api_key:
            return OddsApiResponse(
                ok=False,
                status_code=0,
                payload=None,
                remaining=self.remaining,
                used=None,
                skipped="missing_api_key",
                error="ODDS_API_KEY missing",
            )

        if not self.can_request(purpose=purpose, need=1):
            return OddsApiResponse(
                ok=False,
                status_code=0,
                payload=None,
                remaining=self.remaining,
                used=None,
                skipped="monthly_budget",
                error=(
                    f"Odds API budget reached "
                    f"(month={self.local_requests_month}/{self.monthly_budget}, "
                    f"day={self.local_requests_day}/{self.daily_soft_cap}, "
                    f"remaining={self.remaining}, purpose={purpose})"
                ),
            )

        query = dict(params or {})
        query["apiKey"] = self.api_key
        url = f"{self.base}/{path.lstrip('/')}"
        try:
            response = self.session.get(url, params=query, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return OddsApiResponse(
                ok=False,
                status_code=0,
                payload=None,
                remaining=self.remaining,
                used=None,
                error=redact_secrets(exc),
            )

        remaining = _parse_int_header(
            response, "x-requests-remaining", "X-Requests-Remaining"
        )
        used = _parse_int_header(response, "x-requests-used", "X-Requests-Used")
        self._budget["requests_month"] = int(self._budget.get("requests_month") or 0) + 1
        self._budget["requests_day"] = int(self._budget.get("requests_day") or 0) + 1
        if remaining is not None:
            self._budget["remaining"] = remaining
        if used is not None:
            self._budget["used"] = used
        self._persist_budget()

        if response.status_code >= 400:
            return OddsApiResponse(
                ok=False,
                status_code=response.status_code,
                payload=None,
                remaining=remaining,
                used=used,
                error=f"HTTP {response.status_code}",
            )

        try:
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            return OddsApiResponse(
                ok=False,
                status_code=response.status_code,
                payload=None,
                remaining=remaining,
                used=used,
                error=f"invalid JSON: {redact_secrets(exc)}",
            )

        return OddsApiResponse(
            ok=True,
            status_code=response.status_code,
            payload=payload,
            remaining=remaining,
            used=used,
        )


def _priority(key: str) -> tuple[int, str]:
    """Prefer majors / 1000s, then ATP/WTA tour keys, then the rest."""
    k = key.lower()
    if any(x in k for x in ("wimbledon", "us_open", "french_open", "australian_open")):
        return (0, k)
    if "1000" in k or "masters" in k:
        return (1, k)
    if k in {"tennis_atp", "tennis_wta", "tennis"}:
        return (2, k)
    if k.startswith("tennis_atp") or k.startswith("tennis_wta"):
        return (3, k)
    return (4, k)


def list_active_tennis_sport_keys(
    client: OddsApiClient,
    *,
    cache_hours: float | None = None,
    force_refresh: bool = False,
) -> list[str]:
    """Return active tennis match keys, using a disk cache to avoid /sports spam."""
    cache_hours = float(
        cache_hours
        if cache_hours is not None
        else getattr(settings, "odds_sports_cache_hours", 72)
    )
    cache_path = _sports_cache_path()
    cached = _load_json(cache_path)
    cached_at = float(cached.get("fetched_at_unix") or 0)
    cached_keys = cached.get("keys")
    age_h = (time.time() - cached_at) / 3600.0 if cached_at else 1e9
    if (
        not force_refresh
        and isinstance(cached_keys, list)
        and cached_keys
        and age_h <= max(0.1, cache_hours)
    ):
        return [str(k) for k in cached_keys if str(k).strip()]

    # If the month is already empty, never spend a credit just to refresh cache.
    if not client.can_request(purpose="odds", need=1):
        if isinstance(cached_keys, list) and cached_keys:
            return [str(k) for k in cached_keys if str(k).strip()]
        raise RuntimeError(
            client.requests_left_for("odds") == 0
            and "Odds API monthly/daily budget empty — using no sports keys"
            or "Odds API budget empty"
        )

    response = client.get("sports", purpose="odds")
    if not response.ok:
        if isinstance(cached_keys, list) and cached_keys:
            return [str(k) for k in cached_keys if str(k).strip()]
        raise RuntimeError(response.error or response.skipped or "sports list failed")

    rows = response.payload if isinstance(response.payload, list) else []
    keys: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = str(row.get("key") or "").strip()
        if not key.startswith("tennis"):
            continue
        if key.endswith("_winner") or key.endswith("_outrights"):
            continue
        active = bool(row.get("active", True))
        if not active:
            continue
        keys.append(key)

    keys = sorted(set(keys), key=_priority)
    _save_json(
        cache_path,
        {
            "fetched_at_unix": time.time(),
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "keys": keys,
            "remaining": response.remaining,
        },
    )
    return keys


def select_sport_keys_for_odds_pull(
    discovered: list[str],
    *,
    configured: tuple[str, ...] | list[str] | None = None,
    max_pulls: int | None = None,
) -> list[str]:
    """Choose a small set of sport keys for /odds pulls."""
    max_pulls = max(
        1,
        int(
            max_pulls
            if max_pulls is not None
            else getattr(settings, "odds_max_sport_pulls_per_run", 2)
        ),
    )
    configured = tuple(
        configured
        if configured is not None
        else getattr(settings, "odds_sports", ())
    )
    configured = tuple(k.strip() for k in configured if str(k).strip())
    discovered = [k for k in discovered if str(k).strip()]

    if configured:
        discovered_set = set(discovered)
        selected = [
            k for k in configured if (not discovered_set or k in discovered_set)
        ]
        if not selected and configured:
            selected = list(configured)
        return selected[:max_pulls]

    return sorted(discovered, key=_priority)[:max_pulls]


def upcoming_odds_pull_is_fresh(
    upcoming_path: Path | None = None,
    *,
    min_hours: float | None = None,
) -> bool:
    """True when upcoming.csv exists, non-empty, and recent enough to skip a pull."""
    path = upcoming_path or settings.upcoming_path
    min_hours = float(
        min_hours
        if min_hours is not None
        else getattr(settings, "odds_min_hours_between_odds_pulls", 20)
    )
    if not path.exists():
        return False
    try:
        if path.stat().st_size < 32:
            return False
        age_h = (time.time() - path.stat().st_mtime) / 3600.0
        return age_h <= max(0.0, min_hours)
    except OSError:
        return False


def describe_budget(client: OddsApiClient) -> str:
    return (
        f"month={client.local_requests_month}/{client.monthly_budget} "
        f"day={client.local_requests_day}/{client.daily_soft_cap} "
        f"api_remaining={client.remaining} "
        f"odds_left={client.requests_left_for('odds')} "
        f"settle_left={client.requests_left_for('settle')}"
    )


def budget_query_string(params: dict[str, Any]) -> str:
    """Helper for tests/logging — never include raw apiKey."""
    safe = {k: ("***" if k.lower() in {"apikey", "api_key"} else v) for k, v in params.items()}
    return urlencode(safe, doseq=True)
