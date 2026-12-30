import math
import sys
from zipfile import ZipFile

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from orderbook import features as F
from orderbook import passive as P

START = P.CUTOFF_NS + 2 * P.SECOND


def book():
    return pl.DataFrame({
        "ts_ns": [START + i * P.STEP for i in range(21)],
        "bid_px_1": [99.] * 21, "ask_px_1": [101.] * 21,
        "bid_sz_1": [2.] * 21, "ask_sz_1": [1.] * 21,
    })


def tape(*events):
    # Include prints outside the window to establish trade ID continuity.
    events = [(-1, "buy", 101., 1.), *events, (1100, "sell", 98., 1.)]
    return pl.DataFrame([
        dict(ts_ns=START + ms * F.NS, exch_ns=START + ms * F.NS,
             trade_id=i, taker_side=side, price=px, size=qty)
        for i, (ms, side, px, qty) in enumerate(events, 1)
    ])


def test_fill_priority_equal_volume_and_trade_through():
    trades = tape((50, "sell", 100., 5.), (120, "sell", 99., 1.),
                  (190, "sell", 99., 1.), (220, "buy", 101., 0.5),
                  (300, "buy", 101., 0.6))
    orders, _ = P.simulate_day(book(), trades)
    assert orders.filter(policy="aligned", filled=True)["queue"].to_list() == ["front"]
    assert set(orders.filter(policy="opposite", filled=True)["queue"]) == {"front", "displayed"}
    assert orders.filter(filled=False)["before_fees_bps"].null_count() == 3
    through = tape((100, "sell", 98., .01), (800, "buy", 102., .01))
    orders, _ = P.simulate_day(book(), through)
    assert orders["filled"].all()
    assert orders["before_fees_bps"].to_list() == pytest.approx([0.] * 6)


def test_queue_models_use_first_qualifying_time_and_matching_side():
    trades = tape((110, "sell", 99., 2.), (290, "sell", 99., .2), (330, "sell", 98., 3.))
    b = book().with_columns(
        pl.col(c) + (pl.int_range(pl.len()) >= 13) for c in ("ask_px_1", "bid_px_1"))
    orders, _ = P.simulate_day(b, trades)
    assert not orders.filter(policy="opposite")["filled"].any()
    buy = orders.filter(policy="aligned").sort("queue")
    assert buy["queue"].to_list() == ["displayed", "front", "through"]
    assert buy["markout_1s_bps"].to_list() == pytest.approx([1e4 * math.log(101 / 100), 0., 1e4 * math.log(101 / 100)])
    assert buy["before_fees_bps"].to_list() == pytest.approx([1e4 * math.log(100 / 99), 0., 1e4 * math.log(100 / 99)])


def test_short_adverse_move_and_round_trip_costs():
    trades = tape((800, "buy", 102., 1.))
    b = book().with_columns(
        pl.col(c) + (pl.int_range(pl.len()) >= 8) + (pl.int_range(pl.len()) >= 18)
        for c in ("ask_px_1", "bid_px_1"))
    orders, _ = P.simulate_day(b, trades)
    x = orders.filter(policy="opposite", queue="displayed").row(0, named=True)
    assert x["drift_to_fill_bps"] == pytest.approx(-1e4 * math.log(101 / 100))
    assert x["markout_1s_bps"] == pytest.approx(-1e4 * math.log(102 / 101))
    gross = -1e4 * math.log(103 / 101)
    assert x["before_fees_bps"] == pytest.approx(gross)
    assert gross == pytest.approx(x["entry_half_spread_bps"] + x["drift_to_fill_bps"]
                                  + x["markout_1s_bps"] - x["exit_half_spread_bps"])
    daily = P.daily_stats(orders, "BTC", "a")
    misses, _ = P.simulate_day(book(), tape())
    daily = pl.concat([daily, P.daily_stats(misses, "BTC", "b")])
    summary = P.summarize(daily)
    row = summary.filter(policy="opposite", queue="displayed").row(0, named=True)
    assert (row["fills"], row["quotes"], row["adverse_share"]) == (1, 2, 1)
    fees = P.fee_grid(summary).filter(queue="displayed", maker_bps=40., taker_bps=60.)
    assert fees.filter(policy="opposite")["net_per_fill_bps"].item() == pytest.approx(gross - 100)
    assert fees.filter(policy="opposite")["net_per_quote_bps"].item() == pytest.approx((gross - 100) / 2)
    assert fees.filter(policy="aligned")["net_per_fill_bps"].item() is None
    assert fees.filter(policy="aligned")["net_per_quote_bps"].item() == 0


def test_expiry_delayed_print_duplicate_and_no_quote_based_fills():
    trades = tape((0, "sell", 98., 9.), (100, "sell", 98., 2.),
                  (200, "sell", 99., 1.5), (1000, "buy", 102., 9.))
    trades = trades.with_columns(pl.when(pl.col("trade_id") == 3).then(START - 1)
                                .otherwise(pl.col("exch_ns")).alias("exch_ns"))
    orders, _ = P.simulate_day(book(), trades)
    assert orders.filter(filled=True).select("policy", "queue").rows() == [("aligned", "front")]
    duplicated = pl.concat([trades, trades.filter(trade_id=4)])
    again, _ = P.simulate_day(book(), duplicated)
    assert_frame_equal(orders, again, check_row_order=False)
    b = book().with_columns(pl.col(c) - 4 * (pl.int_range(pl.len()) > 0)
                            for c in ("bid_px_1", "ask_px_1"))
    no_trade, _ = P.simulate_day(b, tape())
    assert not no_trade["filled"].any()


def test_gaps_censor_entire_window_and_schedule_stays_fixed():
    b = book()
    t = tape((70, "sell", 98., 1.))
    assert P.simulate_day(b, t, cutoff=START)[0] is None
    assert P.simulate_day(b.filter(pl.col("ts_ns") != START + P.STEP), t)[0] is None
    assert P.simulate_day(b, t, [(START + 1, START + 20)])[0] is None
    assert P.simulate_day(b.with_columns(bid_px_1=101.), t)[0] is None
    assert P.simulate_day(b.with_columns(bid_sz_1=1.), t)[0] is None
    for broken in (t.head(2), t.tail(2), t.filter(pl.col("trade_id") != 2), t.clear()):
        result, counts = P.simulate_day(b, broken)
        assert result is None and counts["tape_excluded"] == 1
    next_book = b.with_columns(pl.col("ts_ns") + 2 * P.SECOND)
    next_tape = t.with_columns(pl.col("ts_ns", "exch_ns") + 2 * P.SECOND, pl.col("trade_id") + 3)
    orders, _ = P.simulate_day(pl.concat([b, next_book]), pl.concat([t, next_tape]),
                               [(START + 1, START + 20)])
    assert orders["start"].unique().to_list() == [START + 2 * P.SECOND]


def test_cli_writes_only_aggregates(tmp_path, monkeypatch):
    for kind, df in [("book", book()), ("trades", tape((700, "buy", 101., 2.)))]:
        hour = tmp_path / kind / "product=BTC-USD/date=2026-12-01/hour=12"
        hour.mkdir(parents=True)
        df.write_parquet(hour / "part-0.parquet")
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["passive.py", "--data", str(tmp_path), "--output", str(out),
                                      "--products", "BTC-USD"])
    P.main()
    with ZipFile(out / "passive.zip") as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"passive_daily.csv", "passive_summary.csv", "passive_fees.csv",
                                          "passive_coverage.csv", "passive.png"}
        assert pl.read_csv(archive.read("passive_fees.csv")).height == 36
        for name in archive.namelist():
            if name.endswith(".csv"):
                assert not {"ts_ns", "trade_id", "start"} & set(pl.read_csv(archive.read(name)).columns)


def test_ask_policy_reverses_with_imbalance_and_uses_only_entry_sizes():
    b = book().with_columns(bid_sz_1=0.25)
    trades = tape((200, "buy", 101., 0.5))
    orders, _ = P.simulate_day(b, trades)
    assert orders.filter(filled=True).select("policy", "queue").rows() == [("aligned", "front")]
    changed = b.with_columns(pl.when(pl.col("ts_ns") > START).then(0.1)
                             .otherwise(pl.col("ask_sz_1")).alias("ask_sz_1"))
    altered, _ = P.simulate_day(changed, trades)
    assert_frame_equal(orders, altered, check_row_order=False)


def test_summary_weights_returns_by_fills_and_counts_every_quote():
    orders, _ = P.simulate_day(book(), tape((100, "sell", 98., 1.)))
    a = P.daily_stats(orders, "BTC", "a").filter(policy="aligned")
    b = a.with_columns(utc_day=pl.lit("b"), quotes=pl.lit(5), fills=pl.lit(3),
                       before_fees_bps=pl.lit(4.))
    out = P.summarize(pl.concat([a, b], how="vertical_relaxed"))
    assert out["fill_rate"].to_list() == pytest.approx([4 / 6] * 3)
    assert out["before_fees_bps"].to_list() == pytest.approx([3.] * 3)
