"""Shared data types for the tools layer.

The split between `Snapshot` and `Resolution` is the lookahead guard: a Snapshot is
everything an agent may see at decision time; a Resolution holds the outcome and is
only ever read by the scorer.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PricePoint:
    ts: int  # unix seconds, end of the bar
    mid: float  # 0..1 probability of YES
    bid: float | None = None
    ask: float | None = None
    volume: float | None = None


@dataclass(frozen=True)
class MarketMeta:
    """Static facts about a market that existed before the decision time."""

    venue: str  # "kalshi" | "polymarket"
    market_id: str  # Kalshi ticker or Polymarket condition id
    event_id: str  # markets in one event are correlated; used for dedupe + bootstrap
    series: str  # Kalshi series ticker or Polymarket tag slug
    category: str  # normalised: macro | weather | markets | politics | other
    title: str
    rules: str
    scheduled_close_ts: int  # when the market was scheduled to close
    resolution_source: str
    yes_token: str | None = None  # Polymarket CLOB token for YES


@dataclass(frozen=True)
class ContextItem:
    """Outside data shown to seats, stamped with when it was actually available."""

    source: str  # e.g. "NWS GFS MOS (via Iowa Environmental Mesonet)"
    available_ts: int  # unix seconds when this data was public
    text: str


@dataclass(frozen=True)
class Snapshot:
    """Point-in-time view handed to agents. Contains nothing after decision_ts."""

    meta: MarketMeta
    decision_ts: int
    mid: float
    spread: float  # full spread in probability points; half is paid on entry
    spread_is_estimate: bool
    history: tuple[PricePoint, ...] = field(default_factory=tuple)
    context: tuple[ContextItem, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        late = [p for p in self.history if p.ts > self.decision_ts]
        if late:
            raise ValueError(f"lookahead: {len(late)} price points after decision_ts in {self.meta.market_id}")
        late_ctx = [c.source for c in self.context if c.available_ts > self.decision_ts]
        if late_ctx:
            raise ValueError(f"lookahead: context {late_ctx} available after decision_ts in {self.meta.market_id}")


@dataclass(frozen=True)
class Resolution:
    market_id: str
    outcome: int  # 1 = YES, 0 = NO
    resolved_ts: int
