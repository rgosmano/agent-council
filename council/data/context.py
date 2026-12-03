"""Point-in-time outside data for the research brief.

Every item carries `available_ts`, the moment the data was public, and Snapshot
rejects anything later than the decision time. Sources (all free, no API key):

- Weather: NWS GFS MOS forecasts from the Iowa Environmental Mesonet archive, which
  keeps each model run exactly as issued.
- Index levels: FRED daily closes (market closes are never revised).
- Macro: ALFRED vintages, i.e. the numbers as published on a given day, before any
  later revision.

FRED and ALFRED go through the official FRED API, which needs a free key in the
FRED_API_KEY environment variable. Without it, those items are skipped.
"""

from __future__ import annotations

import math
import os
import re
from datetime import date, datetime, timedelta, timezone

from .http import CachedHttp
from .types import ContextItem, Snapshot

IEM_MOS = "https://mesonet.agron.iastate.edu/api/1/mos.json"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"


def fred_key() -> str | None:
    return os.environ.get("FRED_API_KEY") or None

MOS_LAG_S = 5 * 3600  # GFS MOS is published roughly 4h after the model cycle
DAY = 86400

# Kalshi settlement stations, from each series' rules text.
WEATHER_STATIONS = {
    "KXHIGHNY": ("KNYC", "Central Park, New York"),
    "KXHIGHCHI": ("KMDW", "Chicago Midway"),
    "KXHIGHMIA": ("KMIA", "Miami International Airport"),
    "KXHIGHLAX": ("KLAX", "Los Angeles Airport"),
    "KXHIGHAUS": ("KAUS", "Austin Bergstrom"),
    "KXHIGHDEN": ("KDEN", "Denver"),
}
INDEX_SERIES = {"KXINX": ("SP500", "S&P 500"), "KXNASDAQ100": ("NASDAQ100", "Nasdaq-100")}

CPI_MOM = ("CPIAUCSL", "US CPI-U (seasonally adjusted), monthly % change", "pct_mom")
CPI_YOY = ("CPIAUCNS", "US CPI-U (not seasonally adjusted), year-over-year %", "pct_yoy")
CORE_MOM = ("CPILFESL", "US core CPI (seasonally adjusted), monthly % change", "pct_mom")
PAYROLLS = ("PAYEMS", "US nonfarm payrolls, monthly change (thousands)", "diff")
GDP = ("A191RL1Q225SBEA", "US real GDP, % change at annual rate", "level")
MACRO_SERIES = {
    "KXCPI": [CPI_MOM, CORE_MOM],
    "KXCPIYOY": [CPI_YOY, CPI_MOM],
    "KXPAYROLLS": [PAYROLLS],
    "KXGDP": [GDP],
    "KXFED": [CPI_YOY, PAYROLLS],
}
FED_KXSERIES = {"KXFED"}

POLY_FED = re.compile(r"\bfed\b|\bfomc\b|federal reserve", re.I)
POLY_CPI = re.compile(r"\bcpi\b|\binflation\b", re.I)
NON_US = re.compile(
    r"eurozone|euro area|\becb\b|\buk\b|britain|england|canada|japan|china|india|brazil|mexico|germany|france|"
    r"australia|argentin|turkey|russia|korea|israel|new zealand|switzerland|norway|sweden",
    re.I,
)
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def _utc(ts: int) -> datetime:
    return datetime.fromtimestamp(ts, timezone.utc)


def _ts(d: date, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, hour, minute, tzinfo=timezone.utc).timestamp())


def target_date(event_id: str) -> date | None:
    """Kalshi event tickers embed the target date, e.g. KXHIGHNY-26JUL02 -> 2026-07-02."""
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", event_id)
    if not m or m.group(2) not in MONTHS:
        return None
    return date(2000 + int(m.group(1)), MONTHS[m.group(2)], int(m.group(3)))


def _east_date(ts: int) -> date:
    """Conservative US Eastern date (UTC-5 year-round): never later than the true ET date."""
    return (_utc(ts) - timedelta(hours=5)).date()


def _parse_obs(data: dict) -> list[tuple[date, float]]:
    out = []
    for o in data.get("observations", []):
        if o.get("value") in (None, "", "."):
            continue
        try:
            out.append((date.fromisoformat(o["date"]), float(o["value"])))
        except (KeyError, ValueError):
            continue
    return out


class ContextBuilder:
    def __init__(self, http: CachedHttp, api_key: str | None = None):
        self.http = http
        self.api_key = api_key if api_key is not None else fred_key()

    def fred(self, series_id: str, start: date, end: date, vintage: date | None = None) -> list[tuple[date, float]]:
        """Observations in [start, end]; with `vintage`, as they were published on that day."""
        if not self.api_key:
            return []
        params = {
            "series_id": series_id, "api_key": self.api_key, "file_type": "json",
            "observation_start": start.isoformat(), "observation_end": end.isoformat(),
        }
        if vintage:
            params["realtime_start"] = params["realtime_end"] = vintage.isoformat()
        return _parse_obs(self.http.get_json(FRED_API, params))

    def for_snapshot(self, s: Snapshot) -> tuple[ContextItem, ...]:
        m = s.meta
        items: list[ContextItem | None] = []
        if m.venue == "kalshi" and m.series in WEATHER_STATIONS:
            items.append(self.weather(m.series, m.event_id, s.decision_ts))
        if m.venue == "kalshi" and m.series in INDEX_SERIES:
            items.append(self.index_levels(m.series, s.decision_ts))
        if m.venue == "kalshi" and m.series in MACRO_SERIES:
            if m.series in FED_KXSERIES:
                items.append(self.fed_target(s.decision_ts))
            items += [self.macro(sid, label, kind, s.decision_ts) for sid, label, kind in MACRO_SERIES[m.series]]
        if m.venue == "polymarket" and not NON_US.search(m.title):
            if POLY_FED.search(m.title):
                items.append(self.fed_target(s.decision_ts))
                items += [self.macro(*CPI_YOY, s.decision_ts), self.macro(*PAYROLLS, s.decision_ts)]
            elif POLY_CPI.search(m.title):
                items += [self.macro(*CPI_MOM, s.decision_ts), self.macro(*CPI_YOY, s.decision_ts), self.macro(*CORE_MOM, s.decision_ts)]
        return tuple(i for i in items if i is not None)

    # ---- weather ------------------------------------------------------------------
    def weather(self, series: str, event_id: str, decision_ts: int) -> ContextItem | None:
        station, name = WEATHER_STATIONS[series]
        day = target_date(event_id)
        if day is None:
            return None
        valid = f"{(day + timedelta(days=1)).isoformat()} 00:00"  # MOS daytime max is listed at 00Z next day
        latest_run = (decision_ts - MOS_LAG_S) // (6 * 3600) * (6 * 3600)
        runs: list[tuple[int, float]] = []
        for k in range(8):
            rt = latest_run - k * 6 * 3600
            try:
                data = self.http.get_json(IEM_MOS, {"station": station, "model": "GFS", "runtime": _utc(rt).strftime("%Y-%m-%dT%H:%MZ")})
            except Exception:
                continue
            hit = [r for r in data.get("data", []) if r.get("ftime") == valid and r.get("n_x") is not None]
            if hit:
                runs.append((rt, float(hit[0]["n_x"])))
            if len(runs) == 2:
                break
        if not runs:
            return None
        rt, high = runs[0]
        text = f"NWS GFS MOS forecast high at {name} ({station}) for {day.isoformat()}: {high:.0f}°F (model run {_utc(rt):%Y-%m-%d %H:%M} UTC)."
        if len(runs) > 1:
            text += f" Previous run ({_utc(runs[1][0]):%Y-%m-%d %H:%M} UTC): {runs[1][1]:.0f}°F."
        return ContextItem("NWS GFS MOS via Iowa Environmental Mesonet", rt + MOS_LAG_S, text)

    # ---- index levels -------------------------------------------------------------
    def index_levels(self, series: str, decision_ts: int) -> ContextItem | None:
        fred_id, name = INDEX_SERIES[series]
        cutoff = _east_date(decision_ts)  # only closes from days strictly before this
        closes = [(d, v) for d, v in self.fred(fred_id, cutoff - timedelta(days=60), cutoff - timedelta(days=1)) if d < cutoff]
        if len(closes) < 5:
            return None
        rets = [math.log(b / a) for (_, a), (_, b) in zip(closes[-21:-1], closes[-20:])]
        mu = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mu) ** 2 for r in rets) / max(1, len(rets) - 1))
        last_d, last_v = closes[-1]
        recent = ", ".join(f"{d:%b %d} {v:,.2f}" for d, v in closes[-8:])
        body = (
            f"{name} daily closes (latest {last_d.isoformat()}): {recent}. "
            f"20-day realised volatility: {vol * 100:.2f}% per day, about {last_v * vol:,.0f} points for a one-day one-sigma move."
        )
        return ContextItem(f"FRED {fred_id}", _ts(last_d, 21, 30), body)

    # ---- macro ------------------------------------------------------------------------
    def macro(self, series_id: str, label: str, kind: str, decision_ts: int) -> ContextItem | None:
        vintage = (_utc(decision_ts) - timedelta(days=1)).date()
        obs = self.fred(series_id, vintage - timedelta(days=3 * 366), vintage, vintage=vintage)
        if len(obs) < 3:
            return None
        if kind == "pct_mom":
            vals = [(d, (b / a - 1) * 100) for (_, a), (d, b) in zip(obs, obs[1:])]
            fmt = "{:+.2f}"
        elif kind == "pct_yoy":
            by = {d: v for d, v in obs}
            vals = [(d, (v / by[date(d.year - 1, d.month, 1)] - 1) * 100) for d, v in obs if date(d.year - 1, d.month, 1) in by]
            fmt = "{:.2f}"
        elif kind == "diff":
            vals = [(d, b - a) for (_, a), (d, b) in zip(obs, obs[1:])]
            fmt = "{:+,.0f}"
        else:
            vals, fmt = obs, "{:.1f}"
        if not vals:
            return None
        period = "%Y-Q?" if series_id == GDP[0] else "%Y-%m"
        shown = ", ".join(f"{_period(d, period)}: {fmt.format(v)}" for d, v in vals[-6:])
        body = f"{label}, as published on {vintage.isoformat()} (no later revisions): {shown}."
        return ContextItem(f"ALFRED {series_id} vintage {vintage.isoformat()}", _ts(vintage, 23, 59), body)

    def fed_target(self, decision_ts: int) -> ContextItem | None:
        cutoff = _east_date(decision_ts)
        rng = {}
        for sid in ("DFEDTARL", "DFEDTARU"):
            rng[sid] = [(d, v) for d, v in self.fred(sid, cutoff - timedelta(days=400), cutoff - timedelta(days=1)) if d < cutoff]
        if not rng["DFEDTARL"] or not rng["DFEDTARU"]:
            return None
        last_d, lo = rng["DFEDTARL"][-1]
        hi = rng["DFEDTARU"][-1][1]
        changes, prev = [], None
        for d, v in rng["DFEDTARU"]:
            if prev is not None and v != prev:
                changes.append(f"{d.isoformat()} {v - prev:+.2f}")
            prev = v
        hist = "; changes in the past year: " + ", ".join(changes[-4:]) if changes else "; no changes in the past year"
        body = f"Fed funds target range as of {last_d.isoformat()}: {lo:.2f}%-{hi:.2f}%{hist}."
        return ContextItem("FRED DFEDTARL/DFEDTARU", _ts(last_d, 23, 59), body)


def _period(d: date, fmt: str) -> str:
    if fmt == "%Y-Q?":
        return f"{d.year}-Q{(d.month - 1) // 3 + 1}"
    return d.strftime(fmt)
