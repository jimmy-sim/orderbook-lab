import math
import sys
from zipfile import ZipFile

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from orderbook import costs as C
from orderbook import regime_costs as P
from orderbook import regimes as R
from orderbook.fixed_holdout import CUTOFF_NS


def book():
    tick = pl.Series(range(-400, 51))
    mid = 100 + ((tick >= 20) & (tick < 30)).cast(pl.Float64)
    half = 0.01 + (tick == 20).cast(pl.Float64) * 0.02
    return pl.DataFrame({
        "ts_ns": CUTOFF_NS + tick * 100_000_000,
        "bid_px_1": mid - half, "ask_px_1": mid + half,
        "bid_sz_1": 2.0 + (tick == 10) * 17.0 - (tick == 30) * 1.0,
        "ask_sz_1": 1.0 + (tick == 20) * 9.0,
    })


def test_schedule_sides_costs_and_flat_moves():
    trades, limits = P.entries(book(), "BTC")
    _, original = R.classify(R.observations(book()), "BTC")
    assert_frame_equal(limits, original)
    # The zero signal at second 3 is skipped. The last entry has no exit.
    assert trades["ts_ns"].to_list() == [CUTOFF_NS + s * P.SECOND for s in (1, 2, 4, 5)]
    gain = math.log(101 / 100) * 1e4
    spread = (2 + 0.06 / 101 * 1e4) / 2
    assert trades["gross_bps"].to_list() == pytest.approx([gain, gain, 0., None])
    assert trades["spread_bps"].to_list() == pytest.approx([spread, spread, 2., None])
    daily = P.daily_table(trades, "BTC")
    base = P.summarize(daily).filter(volatility="all", depth="all", utc_hours="all")
    assert base["signals"].to_list() == [4, 1]  # strong includes exactly 0.90
    assert base["trades"].to_list() == [3, 1]
    assert base["missing_exits"].to_list() == [1, 0]
    edge = (2 * (gain - spread) - 2) / 3
    assert base["net_bps"][0] == pytest.approx(edge - 10)
    assert base["breakeven_fee_per_side_bps"][0] == pytest.approx(edge / 2)
    grid = P.fee_grid(base.filter(rule="all"))
    assert grid.height == len(C.FEE_TIERS)
    assert grid.filter(tier=C.REFERENCE)["net_bps"][0] == pytest.approx(edge - 120)
    assert grid.filter(fee_per_side_bps=0)["net_bps"][0] == pytest.approx(edge)


@pytest.mark.parametrize("resync", [True, False])
def test_missing_tick_or_resync_censors_exit_without_moving_entry(resync):
    b = book()
    t = CUTOFF_NS + 15 * 100_000_000
    if not resync:
        b = b.filter(pl.col("ts_ns") != t)
    with pytest.raises(ValueError, match="No complete"):
        P.entries(b, "BTC", [(t - 1, t)] if resync else [])
    # Put the break after the first trade but inside the second.
    t += P.SECOND
    b = book() if resync else book().filter(pl.col("ts_ns") != t)
    trades, _ = P.entries(b, "BTC", [(t - 1, t)] if resync else [])
    assert trades["ts_ns"].to_list() == [CUTOFF_NS + P.SECOND, CUTOFF_NS + 2 * P.SECOND]
    assert trades["after_spread_bps"][0] is not None
    assert trades["after_spread_bps"][1] is None
    missing = P.summarize(P.daily_table(trades, "BTC")).filter(trades=0)
    assert missing.height > 0
    assert missing["net_bps"].null_count() == missing.height


def test_later_quotes_do_not_change_entry_regime_or_sign():
    b = book()
    altered = b.with_columns(
        pl.when(pl.col("ts_ns") > CUTOFF_NS + P.SECOND).then(pl.col(c) * 2)
        .otherwise(pl.col(c)).alias(c) for c in ("bid_px_1", "ask_px_1", "bid_sz_1")
    )
    a, thresholds = P.entries(b, "BTC")
    other, new = P.entries(altered, "BTC")
    assert_frame_equal(thresholds, new)
    cols = ["ts_ns", "imb_1", "volatility", "depth", "utc_hours"]
    assert_frame_equal(a.select(cols).head(1), other.select(cols).head(1))
    assert a["gross_bps"][0] != other["gross_bps"][0]


def test_trade_weighting_and_same_date_comparisons():
    trades = pl.DataFrame({
        "utc_day": [1, 1, 1, 2, 2], "imb_1": [0.5] * 5, "utc_hours": ["00–06"] * 5,
        "volatility": ["volatile"] * 5, "depth": ["deep", "deep", "thin", "deep", "thin"],
        "gross_bps": [13., 13., 7., 4., 12.], "spread_bps": [1.] * 5,
        "after_spread_bps": [12., 12., 6., 3., 11.],
    })
    daily = P.daily_table(trades, "BTC")
    assert daily["rule"].unique().to_list() == ["all"]
    deep = P.summarize(daily).filter(depth="deep", volatility="volatile").row(0, named=True)
    assert deep["net_bps"] == pytest.approx(-1.)
    assert deep["profitable_days"] == deep["days_above_baseline"] == 1
    assert deep["median_daily_lift_bps"] == pytest.approx((2 - 4) / 2)


def test_cli_packages_only_aggregates(tmp_path, monkeypatch):
    part = tmp_path / "book/product=BTC-USD/date=2026-12-01/hour=12"
    part.mkdir(parents=True)
    book().write_parquet(part / "part-ticks.parquet")
    out = tmp_path / "results"
    out.mkdir()
    (out / "interaction.zip").write_bytes(b"previous")
    monkeypatch.setattr(sys, "argv", ["regime_costs.py", "--data", str(tmp_path),
                                      "--output", str(out), "--products", "BTC-USD"])
    P.main()
    assert (out / "interaction.zip").read_bytes() == b"previous"
    with ZipFile(out / "regime_costs.zip") as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"regime_costs_daily.csv", "regime_costs_summary.csv",
                                          "regime_costs_thresholds.csv", "regime_costs_fees.csv",
                                          "regime_costs.png"}
        assert "ts_ns" not in pl.read_csv(archive.read("regime_costs_daily.csv")).columns
