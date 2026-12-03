"""Deterministic risk layer. Sizing never comes from an LLM."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .aggregate import CouncilVote
from .data.types import Snapshot


@dataclass(frozen=True)
class Costs:
    kalshi_fee_rate: float
    polymarket_fee_rate: float
    slippage: float

    @classmethod
    def from_cfg(cls, c: dict) -> "Costs":
        return cls(float(c["kalshi_taker_fee_rate"]), float(c["polymarket_fee_rate"]), float(c["slippage"]))

    def entry_price(self, s: Snapshot, side: str) -> float:
        """Price paid per contract for `side`: mid + half spread + slippage."""
        base = s.mid if side == "yes" else 1.0 - s.mid
        return min(0.999, base + s.spread / 2 + self.slippage)

    def fee(self, venue: str, price: float, contracts: int) -> float:
        rate = self.kalshi_fee_rate if venue == "kalshi" else self.polymarket_fee_rate
        raw = rate * contracts * price * (1 - price)
        return math.ceil(raw * 100 - 1e-9) / 100 if venue == "kalshi" else raw  # Kalshi rounds up to the cent

    def per_contract_fee(self, venue: str, price: float) -> float:
        rate = self.kalshi_fee_rate if venue == "kalshi" else self.polymarket_fee_rate
        return rate * price * (1 - price)


@dataclass(frozen=True)
class Trade:
    side: str  # "yes" | "no"
    contracts: int
    price: float
    fee: float
    edge: float

    @property
    def stake(self) -> float:
        return self.contracts * self.price + self.fee

    def pnl(self, outcome: int) -> float:
        won = (outcome == 1) == (self.side == "yes")
        return (self.contracts if won else 0.0) - self.stake


@dataclass(frozen=True)
class Decision:
    trade: Trade | None
    reason: str


class RiskBook:
    """Tracks capital at risk per day and per category. Feed markets in decision order."""

    def __init__(self, risk: dict, costs: Costs):
        self.r = risk
        self.costs = costs
        self.bankroll = float(risk["bankroll"])
        if float(risk["kelly_fraction"]) > 0.25:
            raise ValueError("kelly_fraction above 0.25 is not allowed")
        self.day_stake: dict[str, float] = defaultdict(float)
        self.cat_day_stake: dict[tuple[str, str], float] = defaultdict(float)

    def decide(self, s: Snapshot, vote: CouncilVote | None, day: str) -> Decision:
        r = self.r
        if vote is None:
            return Decision(None, "no valid seat forecasts")
        if (s.meta.scheduled_close_ts - s.decision_ts) / 60 < float(r["min_minutes_to_close"]):
            return Decision(None, "too close to resolution")
        if vote.confidence < float(r["min_council_confidence"]):
            return Decision(None, f"council confidence {vote.confidence:.2f} below minimum")

        best: tuple[float, str, float] | None = None
        for side in ("yes", "no"):
            q = vote.fair_prob if side == "yes" else 1 - vote.fair_prob
            price = self.costs.entry_price(s, side)
            cost = price + self.costs.per_contract_fee(s.meta.venue, price)
            edge = q - cost
            if best is None or edge > best[0]:
                best = (edge, side, price)
        assert best is not None
        edge, side, price = best
        if edge <= float(r["edge_threshold"]):
            return Decision(None, f"edge {edge:+.3f} after costs below threshold")
        if not vote.majority_supports(side):
            return Decision(None, f"seat majority did not vote buy_{side}")

        q = vote.fair_prob if side == "yes" else 1 - vote.fair_prob
        unit_cost = price + self.costs.per_contract_fee(s.meta.venue, price)
        kelly = (q - unit_cost) / (1 - unit_cost)
        stake = self.bankroll * min(float(r["kelly_fraction"]) * kelly, float(r["max_stake_per_market"]))
        day_left = self.bankroll * float(r["max_stake_per_day"]) - self.day_stake[day]
        cat_left = self.bankroll * float(r["max_stake_per_category_per_day"]) - self.cat_day_stake[(day, s.meta.category)]
        stake = min(stake, day_left, cat_left)
        contracts = int(stake // unit_cost)
        while contracts > 0 and contracts * price + self.costs.fee(s.meta.venue, price, contracts) > stake:
            contracts -= 1
        if contracts <= 0:
            return Decision(None, "daily or category limit reached" if min(day_left, cat_left) < unit_cost else "stake below one contract")
        trade = Trade(side, contracts, price, self.costs.fee(s.meta.venue, price, contracts), edge)
        self.day_stake[day] += trade.stake
        self.cat_day_stake[(day, s.meta.category)] += trade.stake
        return Decision(trade, f"buy {side}: edge {edge:+.3f}")
