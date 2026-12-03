"""Polymarket public data: Gamma API (markets/events) + CLOB price history.

The CLOB history endpoint gives traded/mid price only, not historical bid/ask, so
the spread is a configured estimate and is flagged as such in every snapshot.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .http import CachedHttp
from .types import MarketMeta, PricePoint, Resolution, Snapshot

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

TAG_CATEGORY = {
    "fed": "macro",
    "economy": "macro",
    "inflation": "macro",
    "weather": "weather",
    "climate": "weather",
    "politics": "politics",
    "geopolitics": "politics",
    "elections": "politics",
    "stocks": "markets",
    "crypto": "markets",
}
SHORT_HORIZON = re.compile(r"up or down|\d{1,2}:\d{2}\s*(am|pm)", re.I)
MAX_HISTORY_WINDOW_S = 14 * 86400  # CLOB rejects longer windows


def _ts(s: str | None) -> int | None:
    if not s:
        return None
    s = s.replace("Z", "+00:00").replace(" ", "T", 1)
    if re.search(r"[+-]\d{2}$", s):
        s += ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


class Polymarket:
    venue = "polymarket"

    def __init__(self, http: CachedHttp, spread_estimate: float = 0.02):
        self.http = http
        self.spread_estimate = spread_estimate

    def get_history(self, token: str, start_ts: int, end_ts: int, fidelity_min: int = 60) -> list[PricePoint]:
        start_ts = max(start_ts, end_ts - MAX_HISTORY_WINDOW_S)
        data = self.http.get_json(
            f"{CLOB}/prices-history",
            {"market": token, "startTs": start_ts, "endTs": end_ts, "fidelity": fidelity_min},
        )
        hist = data.get("history", []) if isinstance(data, dict) else []
        return [PricePoint(ts=int(h["t"]), mid=float(h["p"])) for h in hist if int(h["t"]) <= end_ts]

    def list_resolved(self, tag: str, start_ts: int, end_ts: int, min_volume: float, log=print) -> list[tuple[MarketMeta, Resolution]]:
        out = []
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        window = 7 * 86400  # Gamma rejects offsets past ~2000, so page through short date windows
        lo = start_ts
        while lo <= end_ts:
            hi = min(end_ts, lo + window - 1)
            offset = 0
            while True:
                params = {
                    "closed": "true",
                    "tag_slug": tag,
                    "end_date_min": datetime.fromtimestamp(lo, timezone.utc).strftime(fmt),
                    "end_date_max": datetime.fromtimestamp(hi, timezone.utc).strftime(fmt),
                    "limit": 100,
                    "offset": offset,
                    "order": "id",
                    "ascending": "true",
                }
                try:
                    events = self.http.get_json(f"{GAMMA}/events", params)
                except Exception as exc:
                    log(f"polymarket {tag}: stopped paging a window at offset {offset} ({exc})")
                    break
                if not events:
                    break
                for e in events:
                    for m in e.get("markets") or []:
                        item = self._parse(e, m, tag, start_ts, end_ts, min_volume)
                        if item:
                            out.append(item)
                offset += len(events)
                if len(events) < 100:
                    break
            lo = hi + 1
        return out

    def _parse(self, e: dict, m: dict, tag: str, start_ts: int, end_ts: int, min_volume: float):
        try:
            outcomes = json.loads(m.get("outcomes") or "[]")
            prices = [float(p) for p in json.loads(m.get("outcomePrices") or "[]")]
            tokens = json.loads(m.get("clobTokenIds") or "[]")
        except (ValueError, TypeError):
            return None
        if outcomes != ["Yes", "No"] or len(tokens) != 2 or sorted(prices) != [0.0, 1.0]:
            return None  # non-binary or not cleanly resolved (e.g. 50/50)
        if m.get("umaResolutionStatus") != "resolved" or float(m.get("volumeNum") or 0) < min_volume:
            return None
        if SHORT_HORIZON.search(m.get("question", "")):
            return None
        scheduled = _ts(m.get("endDate"))
        closed = _ts(m.get("closedTime"))
        if scheduled is None or closed is None or not (start_ts <= scheduled <= end_ts):
            return None
        meta = MarketMeta(
            venue=self.venue,
            market_id=m["conditionId"],
            event_id=str(e["id"]),
            series=tag,
            category=TAG_CATEGORY.get(tag, "other"),
            title=m.get("question", ""),
            rules=m.get("description", ""),
            scheduled_close_ts=scheduled,
            resolution_source=m.get("resolutionSource") or "UMA oracle, per the rules text",
            yes_token=tokens[0],
        )
        return meta, Resolution(m["conditionId"], 1 if prices[0] == 1.0 else 0, closed)

    def snapshot(self, meta: MarketMeta, decision_ts: int, resolved_ts: int, lookback_h: int = 168) -> Snapshot | None:
        if resolved_ts <= decision_ts:
            return None  # market already closed at decision time
        hist = self.get_history(meta.yes_token or "", decision_ts - lookback_h * 3600, decision_ts)
        if not hist or decision_ts - hist[-1].ts > 24 * 3600:
            return None
        return Snapshot(
            meta=meta,
            decision_ts=decision_ts,
            mid=hist[-1].mid,
            spread=self.spread_estimate,
            spread_is_estimate=True,
            history=tuple(hist),
        )
