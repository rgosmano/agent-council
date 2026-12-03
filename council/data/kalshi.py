"""Kalshi public market data (read-only, no API key).

Kalshi moves markets settled before its "historical cutoff" to /historical/*; field
names there drop the `_dollars` suffix. Both are handled here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterator

from .http import CachedHttp
from .types import MarketMeta, PricePoint, Resolution, Snapshot

BASE = "https://api.elections.kalshi.com/trade-api/v2"

CATEGORY_MAP = {
    "Economics": "macro",
    "Climate and Weather": "weather",
    "Financials": "markets",
    "Commodities": "markets",
    "Crypto": "markets",
    "Politics": "politics",
    "Elections": "politics",
    "World": "politics",
}


def _ts(iso: str | None) -> int | None:
    if not iso:
        return None
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


def _num(d: dict | None, *keys: str) -> float | None:
    if not d:
        return None
    for k in keys:
        v = d.get(k)
        if v not in (None, ""):
            return float(v)
    return None


class Kalshi:
    venue = "kalshi"

    def __init__(self, http: CachedHttp):
        self.http = http
        self._series: dict[str, dict] = {}
        self._cutoff: int | None = None

    # ---- tools layer -------------------------------------------------------
    def series_info(self, series: str) -> dict:
        if series not in self._series:
            self._series[series] = self.http.get_json(f"{BASE}/series/{series}").get("series", {})
        return self._series[series]

    def get_market(self, ticker: str) -> dict:
        try:
            return self.http.get_json(f"{BASE}/markets/{ticker}")["market"]
        except Exception:
            return self.http.get_json(f"{BASE}/historical/markets/{ticker}")["market"]

    def historical_cutoff(self) -> int:
        """Markets settled before this live only under /historical/*."""
        if self._cutoff is None:
            try:
                self._cutoff = _ts(self.http.get_json(f"{BASE}/historical/cutoff").get("market_settled_ts")) or 0
            except Exception:
                self._cutoff = 0
        return self._cutoff

    def get_history(self, series: str, ticker: str, start_ts: int, end_ts: int, interval_min: int = 60,
                    close_ts: int | None = None) -> list[PricePoint]:
        params = {"start_ts": start_ts, "end_ts": end_ts, "period_interval": interval_min}
        candles = []
        live = f"{BASE}/series/{series}/markets/{ticker}/candlesticks"
        hist = f"{BASE}/historical/markets/{ticker}/candlesticks"
        # Route by Kalshi's cutoff to avoid a wasted call; fall back to the other one.
        old = close_ts is not None and close_ts < self.historical_cutoff()
        for url in ((hist, live) if old else (live, hist)):
            try:
                candles = self.http.get_json(url, params).get("candlesticks") or []
            except Exception:
                candles = []
            if candles:
                break
        points = []
        for c in candles:
            bid = _num(c.get("yes_bid"), "close_dollars", "close")
            ask = _num(c.get("yes_ask"), "close_dollars", "close")
            last = _num(c.get("price"), "close_dollars", "close")
            vol = _num(c, "volume_fp", "volume")
            if bid is not None and ask is not None and 0 < bid < ask < 1:
                mid = (bid + ask) / 2
            elif last is not None:
                mid = last
            else:
                continue
            points.append(PricePoint(ts=int(c["end_period_ts"]), mid=mid, bid=bid, ask=ask, volume=vol))
        return [p for p in points if p.ts <= end_ts]

    # ---- discovery -----------------------------------------------------------
    def _paginate(self, url: str, params: dict) -> Iterator[dict]:
        cursor = None
        while True:
            q = dict(params, limit=1000)
            if cursor:
                q["cursor"] = cursor
            data = self.http.get_json(url, q)
            yield from data.get("markets", [])
            cursor = data.get("cursor")
            if not cursor or not data.get("markets"):
                return

    def list_resolved(self, series: str, start_ts: int, end_ts: int) -> list[tuple[MarketMeta, Resolution]]:
        """Settled binary markets in `series` whose scheduled close is in [start_ts, end_ts]."""
        info = self.series_info(series)
        category = CATEGORY_MAP.get(info.get("category", ""), "other")
        sources = "; ".join(f"{s.get('name')} ({s.get('url')})" for s in info.get("settlement_sources") or []) or "see rules"
        raw: dict[str, dict] = {}
        live = {"series_ticker": series, "status": "settled", "min_close_ts": start_ts, "max_close_ts": end_ts}
        for m in self._paginate(f"{BASE}/markets", live):
            raw[m["ticker"]] = m
        # Historical endpoint ignores time filters; filter client-side.
        for m in self._paginate(f"{BASE}/historical/markets", {"series_ticker": series}):
            raw.setdefault(m["ticker"], m)

        out = []
        for m in raw.values():
            if m.get("market_type") != "binary" or m["ticker"].startswith("KXMVE"):
                continue
            if m.get("result") not in ("yes", "no"):
                continue  # voided or not settled
            close = _ts(m.get("close_time"))
            expected = _ts(m.get("expected_expiration_time"))
            if close is None or not (start_ts <= close <= end_ts):
                continue
            # A market that closed early (event happened) has no clean scheduled anchor.
            if m.get("can_close_early") and expected and close < expected - 86400:
                continue
            rules = (m.get("rules_primary") or "") + ("\n" + m["rules_secondary"] if m.get("rules_secondary") else "")
            meta = MarketMeta(
                venue=self.venue,
                market_id=m["ticker"],
                event_id=m["event_ticker"],
                series=series,
                category=category,
                title=m.get("title") or m["ticker"],
                rules=rules.strip(),
                scheduled_close_ts=close,
                resolution_source=sources,
            )
            settled = _ts(m.get("settlement_ts")) or close
            out.append((meta, Resolution(m["ticker"], 1 if m["result"] == "yes" else 0, settled)))
        return out

    def snapshot(self, meta: MarketMeta, decision_ts: int, lookback_h: int = 168) -> Snapshot | None:
        hist = self.get_history(meta.series, meta.market_id, decision_ts - lookback_h * 3600, decision_ts,
                                close_ts=meta.scheduled_close_ts)
        quoted = [p for p in hist if p.bid is not None and p.ask is not None and 0 < p.bid < p.ask < 1]
        if not quoted:
            return None
        last = quoted[-1]
        if decision_ts - last.ts > 24 * 3600:
            return None  # stale quote
        return Snapshot(
            meta=meta,
            decision_ts=decision_ts,
            mid=last.mid,
            spread=last.ask - last.bid,
            spread_is_estimate=False,
            history=tuple(hist),
        )
