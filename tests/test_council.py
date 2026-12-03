import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from council import cli, report
from council.aggregate import aggregate, weighted_median
from council.config import Config
from council.council import run_market
from council.data.kalshi import Kalshi
from council.data.types import MarketMeta, PricePoint, Resolution, Snapshot
from council.ledger import Ledger
from council.prompts import research_brief
from council.risk import Costs, RiskBook
from council.scoring import brier, logloss, paired_bootstrap, pnl_summary
from council.seats import CodexBackend, SeatOutput, build_roster, validate_output

CFG = Config.load()
DAY = 86400


def meta(i=0, venue="kalshi", category="macro", close=1_800_000_000):
    return MarketMeta(venue, f"M{i}", f"E{i}", "KXTEST", category, f"Market {i}", "Rules text.", close, "BLS")


def snap(i=0, mid=0.5, spread=0.02, **kw):
    m = meta(i, **kw)
    d = m.scheduled_close_ts - DAY
    hist = tuple(PricePoint(d - h * 3600, mid) for h in range(10, -1, -1))
    return Snapshot(m, d, mid, spread, False, hist)


# ---- lookahead guards ------------------------------------------------------
def test_snapshot_rejects_future_prices():
    m = meta()
    d = m.scheduled_close_ts - DAY
    with pytest.raises(ValueError, match="lookahead"):
        Snapshot(m, d, 0.5, 0.02, False, (PricePoint(d + 1, 0.9),))


def test_agent_visible_types_carry_no_outcome():
    names = {f.name for f in fields(MarketMeta)} | {f.name for f in fields(Snapshot)}
    assert not names & {"outcome", "result", "settlement_value", "expiration_value", "resolved_ts"}


def test_kalshi_snapshot_drops_candles_after_decision():
    class FakeHttp:
        def get_json(self, url, params=None):
            d = params["end_ts"]
            mk = lambda ts, b, a: {"end_period_ts": ts, "yes_bid": {"close_dollars": b}, "yes_ask": {"close_dollars": a}, "price": {}}
            # API bug simulation: one candle after end_ts must never reach the agent
            return {"candlesticks": [mk(d - 7200, "0.40", "0.44"), mk(d, "0.41", "0.45"), mk(d + 3600, "0.95", "0.97")]}

    m = meta()
    s = Kalshi(FakeHttp()).snapshot(m, m.scheduled_close_ts - DAY)
    assert s is not None and all(p.ts <= s.decision_ts for p in s.history)
    assert s.mid == pytest.approx(0.43) and s.spread == pytest.approx(0.04)


def test_brief_marks_market_text_as_untrusted():
    b = research_brief(snap())
    assert "<market_data>" in b and "</market_data>" in b and "Market price (mid) now: 0.500" in b


# ---- aggregation -------------------------------------------------------------
def test_weighted_median_ignores_one_wild_seat():
    assert weighted_median([0.40, 0.42, 0.45, 0.99], [1, 1, 1, 1]) == pytest.approx(0.435)
    assert weighted_median([0.40, 0.42, 0.45, 0.99, 0.43], [1] * 5) == 0.43


def test_aggregate_counts_votes():
    v = aggregate([(0.6, 0.5, "buy_yes"), (0.62, 0.7, "buy_yes"), (0.5, 0.2, "no_trade")])
    assert v.n_seats == 3 and v.majority_supports("yes") and not v.majority_supports("no")


def test_validate_output_clips_and_rejects():
    ok = SeatOutput(fair_prob=1.0, confidence=0.5, horizon="1d", key_evidence=list("abcdefg"), what_would_change_my_mind="x", action="no_trade")
    v = validate_output(ok)
    assert v.fair_prob == 0.99 and len(v.key_evidence) == 5
    with pytest.raises(ValueError):
        validate_output(ok.model_copy(update={"confidence": 1.5}))


# ---- risk layer ----------------------------------------------------------------
def risk(**over):
    r = dict(CFG["risk"])
    r.update(over)
    return RiskBook(r, Costs.from_cfg(CFG["costs"]))


def test_no_trade_when_edge_below_costs():
    v = aggregate([(0.53, 0.9, "buy_yes")] * 3)
    assert risk().decide(snap(mid=0.5, spread=0.04), v, "d").trade is None


def test_trade_sizing_capped_and_costed():
    book = risk()
    v = aggregate([(0.75, 0.9, "buy_yes")] * 3)
    d = book.decide(snap(mid=0.5), v, "d")
    t = d.trade
    assert t and t.side == "yes"
    assert t.price == pytest.approx(0.5 + 0.01 + 0.005)
    assert t.stake <= book.bankroll * CFG["risk"]["max_stake_per_market"] + 1e-9
    assert t.fee == pytest.approx(math.ceil(0.07 * t.contracts * t.price * (1 - t.price) * 100) / 100)
    assert t.pnl(1) == pytest.approx(t.contracts - t.stake) and t.pnl(0) == pytest.approx(-t.stake)


def test_daily_and_category_caps():
    book = risk(max_stake_per_market=0.05, max_stake_per_category_per_day=0.06)
    v = aggregate([(0.9, 0.9, "buy_yes")] * 3)
    first = book.decide(snap(0, mid=0.5), v, "d").trade
    second = book.decide(snap(1, mid=0.5), v, "d").trade
    third = book.decide(snap(2, mid=0.5), v, "d")
    assert first and second and first.stake + second.stake <= 600 + 1e-6
    assert third.trade is None and "limit" in third.reason


def test_needs_seat_majority_and_confidence():
    assert risk().decide(snap(), aggregate([(0.9, 0.9, "no_trade")] * 3), "d").trade is None
    assert risk().decide(snap(), aggregate([(0.9, 0.1, "buy_yes")] * 3), "d").trade is None


def test_kelly_fraction_hard_cap():
    with pytest.raises(ValueError):
        risk(kelly_fraction=0.5)


# ---- scoring -------------------------------------------------------------------
def test_scores():
    assert brier(0.7, 1) == pytest.approx(0.09)
    assert logloss(0.0, 1) == pytest.approx(-math.log(0.01))
    ci = paired_bootstrap([0.9, 0.8, 0.2], [0.5, 0.5, 0.5], [1, 1, 0], ["a", "b", "c"])
    assert ci["diff"] < 0 and ci["lo"] <= ci["diff"] <= ci["hi"]
    p = pnl_summary([{"stake": 10, "pnl": -10, "resolved_ts": 1}, {"stake": 10, "pnl": 5, "resolved_ts": 2}], 1000)
    assert p["total_pnl"] == -5 and p["max_drawdown"] == 10


# ---- Codex isolation -------------------------------------------------------------
def test_codex_runs_read_only_in_empty_dir(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        work = Path(cmd[cmd.index("-C") + 1])
        seen["files"] = list(work.iterdir())
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_text(json.dumps(dict(fair_prob=0.4, confidence=0.5, horizon="1d", key_evidence=["x"], what_would_change_my_mind="y", action="no_trade")))

        class P:
            returncode, stdout, stderr = 0, "model: gpt-test\n", ""

        return P()

    monkeypatch.setattr("council.seats.shutil.which", lambda _: "codex")
    monkeypatch.setattr("council.seats.subprocess.run", fake_run)
    res = CodexBackend().call("sys", "user", "k")
    cmd = seen["cmd"]
    assert cmd[cmd.index("-s") + 1] == "read-only" and "web_search=disabled" in cmd
    assert seen["files"] == [] and res.model == "codex:gpt-test" and res.output.fair_prob == 0.4


# ---- end-to-end stub pipeline ------------------------------------------------------
def test_stub_pipeline_end_to_end(tmp_path, monkeypatch):
    items = [(snap(i, mid=0.3 + 0.04 * i, category=["macro", "weather"][i % 2]), Resolution(f"M{i}", i % 2, 1_800_000_000 + i)) for i in range(10)]
    roster = build_roster("stub")
    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.start_run("t", "dev", "stub", "h", "u", "v1", {})
    book = risk()
    with ThreadPoolExecutor(8) as pool:
        for s, _ in items:
            mr = run_market(s, roster, pool)
            assert len(mr.seat_results) == 5 and mr.baseline and mr.vote
            ledger.record_market("t", mr, book.decide(s, mr.vote, "d"), {}, "v1")
    ledger.record_outcomes([r for _, r in items])
    ledger.finish_run("t")
    monkeypatch.setattr(report, "load_universe", lambda: items)
    monkeypatch.setattr(report, "REPORT_DIR", tmp_path)
    text = report.build_report("t", CFG, ledger).read_text(encoding="utf-8")
    assert "STUB RUN" in text and "Verdict" in text and "Always NO" in text and "contrarian" in text


def test_holdout_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    (tmp_path / "split.json").write_text(json.dumps({"dev": [], "holdout": [], "universe_sha256": "u"}))
    args = type("A", (), {"mode": "stub", "resume": None, "confirm_holdout": True})()
    with pytest.raises(SystemExit, match="only runs live"):
        cli._check_holdout(args, CFG, Ledger(tmp_path / "l.sqlite"))
    args.mode = "live"
    with pytest.raises(SystemExit, match="freeze"):
        cli._check_holdout(args, CFG, Ledger(tmp_path / "l.sqlite"))
    (tmp_path / "frozen.json").write_text(json.dumps({"design_hash": "stale", "universe_sha256": "u"}))
    with pytest.raises(SystemExit, match="Design changed"):
        cli._check_holdout(args, CFG, Ledger(tmp_path / "l.sqlite"))
    (tmp_path / "frozen.json").write_text(json.dumps({"design_hash": CFG.design_hash(), "universe_sha256": "u"}))
    led = Ledger(tmp_path / "l.sqlite")
    cli._check_holdout(args, CFG, led)  # passes once
    led.start_run("holdout-live-1", "holdout", "live", "h", "u", "v1", {})
    with pytest.raises(SystemExit, match="already run"):
        cli._check_holdout(args, CFG, led)


def test_snapshot_roundtrip():
    from council.universe import snapshot_from_dict

    s = snap(3)
    assert snapshot_from_dict(json.loads(json.dumps(asdict(s)))) == s


def test_exclusions_drop_unseeable_markets():
    from council.universe import apply_exclusions

    def item(title):
        m = MarketMeta("polymarket", title, title, "politics", "politics", title, "", 1, "")
        return m, Resolution(title, 0, 1)

    keep_titles = ["Will Lula win the 2026 Brazilian presidential election?", "Will Core CPI MoM be 0.2% in July?",
                   "Will there be no change in Fed interest rates after the October 2026 meeting?"]
    drop_titles = ["Will Elon Musk post 40-64 tweets from August 22 to August 24, 2026?",
                   "Will 50-74 ships transit the Strait of Hormuz between July 20-July 26?",
                   "Will NVIDIA be the largest company in the world by market cap on July 31?",
                   "Republican House odds dip to 5% by October 31?",
                   "Will the S&P 500 be between 7400 and 7424.9999 on Jul 24, 2026 at 4pm EDT?"]
    kept, dropped = apply_exclusions([item(t) for t in keep_titles + drop_titles], CFG["exclude"]["title_patterns"])
    assert [m.title for m, _ in kept] == keep_titles
    assert [m.title for m in dropped] == drop_titles


# ---- point-in-time context -------------------------------------------------------
from datetime import date, datetime, timezone  # noqa: E402

from council.data.context import MOS_LAG_S, ContextBuilder, target_date  # noqa: E402
from council.data.types import ContextItem  # noqa: E402


def _ts(y, m, d, h=0):
    return int(datetime(y, m, d, h, tzinfo=timezone.utc).timestamp())


def test_snapshot_rejects_late_context():
    m = meta()
    d = m.scheduled_close_ts - DAY
    with pytest.raises(ValueError, match="context"):
        Snapshot(m, d, 0.5, 0.02, False, (), (ContextItem("x", d + 1, "future"),))


def test_target_date_from_event_ticker():
    assert target_date("KXHIGHNY-26JUL02") == date(2026, 7, 2)
    assert target_date("KXINX-26NOV20H1600") == date(2026, 11, 20)
    assert target_date("no-date-here") is None


def test_weather_uses_only_runs_published_before_decision():
    asked = []

    class FakeHttp:
        def get_json(self, url, params=None):
            asked.append(params["runtime"])
            rt = datetime.strptime(params["runtime"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
            return {"data": [{"ftime": "2026-07-03 00:00", "n_x": 90.0 + rt.hour / 6}]}

    decision = _ts(2026, 7, 2, 5)  # 1am ET on the target day
    item = ContextBuilder(FakeHttp(), api_key="").weather("KXHIGHNY", "KXHIGHNY-26JUL02", decision)
    assert item and item.available_ts <= decision
    assert asked[0] == "2026-07-02T00:00Z"  # 00Z run is public by 05Z (5h lag)
    assert "90°F" in item.text and "Previous run (2026-07-01 18:00 UTC): 93°F" in item.text
    late = ContextBuilder(FakeHttp(), api_key="").weather("KXHIGHNY", "KXHIGHNY-26JUL02", _ts(2026, 7, 2, 4))
    assert late.available_ts == _ts(2026, 7, 1, 18) + MOS_LAG_S


class FakeFred:
    def __init__(self, series):
        self.series, self.calls = series, []

    def get_json(self, url, params=None):
        self.calls.append(dict(params))
        obs = self.series[params["series_id"]]
        lo, hi = date.fromisoformat(params["observation_start"]), date.fromisoformat(params["observation_end"])
        return {"observations": [{"date": d.isoformat(), "value": str(v)} for d, v in obs if lo <= d <= hi]}


def test_macro_requests_vintage_day_before_decision():
    months = [date(2026, m, 1) for m in range(1, 7)]
    fake = FakeFred({"PAYEMS": list(zip(months, [100, 110, 130, 120, 150, 151]))})
    decision = _ts(2026, 7, 2, 12)
    item = ContextBuilder(fake, api_key="k").macro("PAYEMS", "payrolls", "diff", decision)
    assert fake.calls[0]["realtime_start"] == fake.calls[0]["realtime_end"] == "2026-07-01"
    assert item.available_ts <= decision and "2026-06: +1" in item.text and "2026-02: +10" in item.text


def test_index_closes_stop_before_decision_day():
    days = [date(2026, 7, d) for d in range(1, 17)]
    fake = FakeFred({"SP500": [(d, 7000 + i) for i, d in enumerate(days)]})
    decision = _ts(2026, 7, 15, 20)  # 4pm ET on Jul 15: that day's close is not final yet
    item = ContextBuilder(fake, api_key="k").index_levels("KXINX", decision)
    assert "latest 2026-07-14" in item.text and "Jul 15" not in item.text
    assert item.available_ts <= decision


def test_no_fred_key_means_no_fred_calls():
    fake = FakeFred({})
    assert ContextBuilder(fake, api_key="").macro("PAYEMS", "p", "diff", _ts(2026, 7, 2)) is None
    assert fake.calls == []


def test_http_errors_never_include_query_strings(tmp_path, monkeypatch):
    from council.data.http import CachedHttp

    class Resp:
        status_code, text, headers = 403, "", {}

    http = CachedHttp(tmp_path)
    monkeypatch.setattr(http._session, "get", lambda *a, **k: Resp())
    with pytest.raises(LookupError) as exc:
        http.get_json("https://api.stlouisfed.org/fred/series/observations", {"api_key": "SECRET123"})
    assert "SECRET123" not in str(exc.value) and "api.stlouisfed.org" in str(exc.value)
