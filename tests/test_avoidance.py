import math
import sys
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from orderbook import avoidance as A
from orderbook import passive as P

SECOND, STEP, CUT = P.SECOND, P.STEP, A.CUTOFF_NS


def book():
    t = np.arange(-10, 11)
    mid = 100 + (t >= 0)
    return pl.DataFrame(dict(ts_ns=CUT + t * STEP, bid_px_1=mid - .01, ask_px_1=mid + .01,
                             bid_sz_1=[1.] * len(t), ask_sz_1=[3.] * len(t)))


def test_features_stop_at_submission_and_respect_direction():
    b = book()
    x = A.predictors(b, pl.Series([CUT]))
    assert x["imbalance_abs"].item() == .5
    assert x["signed_move_1s"].item() == pytest.approx(-1e4 * math.log(101 / 100))
    assert x["volatility_1s"].item() > 0
    altered = b.with_columns(pl.when(pl.col("ts_ns") > CUT).then(pl.col(c) * 2)
                             .otherwise(pl.col(c)).alias(c) for c in P.BOOK[1:])
    assert_frame_equal(x, A.predictors(altered, pl.Series([CUT])))


def test_history_never_bridges_bad_ticks_or_resyncs():
    b = book()
    missing = b.filter(pl.col("ts_ns") != CUT - STEP)
    crossed = b.with_columns(pl.when(pl.col("ts_ns") == CUT - STEP).then(200.)
                             .otherwise(pl.col("bid_px_1")).alias("bid_px_1"))
    for quotes, gaps in [(b, [(CUT - 1, CUT - 1)]), (missing, []), (crossed, []),
                         (b.tail(11), [])]:
        x = A.predictors(quotes, pl.Series([CUT]), gaps)
        assert x["missing_history"].item() == 1
        assert x["signed_move_1s"].item() == x["volatility_1s"].item() == 0
        assert x["imbalance_abs"].item() == .5


def training_sample():
    return pl.DataFrame({
        "start": [CUT + t * SECOND for t in range(-12, 6, 2)],
        "markout_1s_bps": [1., 0., -1., -1., None, 1., 1., None, -1.],
        "imbalance_abs": [.1, .2, .3, .4, .5, .9, .9, .1, .9],
        **{c: [0.] * 9 for c in A.FEATURES[1:]},
    })


def test_score_excludes_boundary_labels_and_never_uses_future_fills():
    sample = training_sample()
    decision, info = A.score(sample, "BTC")
    assert info["train_quotes"] == 5 and info["train_fills"] == 4
    assert info["train_adverse_share"] == .5
    assert decision.rows() == [(CUT + 2 * SECOND, True), (CUT + 4 * SECOND, False)]
    altered = sample.with_columns(pl.when(pl.col("start") >= CUT - 2 * SECOND).then(-9.)
                                  .otherwise(pl.col("markout_1s_bps")).alias("markout_1s_bps"))
    other, new = A.score(altered, "BTC")
    assert_frame_equal(decision, other)
    assert new["threshold"] == info["threshold"] and new["test_auc"] is None
    # A shift in later risk scores cannot move the cutoff or the first decision.
    shifted = sample.with_columns(pl.when(pl.col("start") > CUT + 2 * SECOND).then(.01)
                                  .otherwise(pl.col("imbalance_abs")).alias("imbalance_abs"))
    other, new = A.score(shifted, "BTC")
    assert new["threshold"] == info["threshold"]
    assert other["keep"].to_list() == [True, True]


def test_missing_training_data_fails_closed():
    with pytest.raises(ValueError, match="earlier fills"):
        A.score(training_sample().tail(2), "BTC")
    with pytest.raises(ValueError, match="both adverse"):
        A.score(training_sample().with_columns(markout_1s_bps=pl.lit(-1.)), "BTC")


def test_expected_random_tracks_each_days_submission_count():
    sample = pl.DataFrame({
        "utc_day": ["a", "a", "a", "a", "b", "b"], "queue": ["displayed"] * 6,
        "filled": [True, False, True, True, True, False],
        "keep": [True, True, False, False, False, False],
        "markout_1s_bps": [0., None, -2., -1., 1., None],
        "before_fees_bps": [1., None, -2., -2., 3., None],
    })
    daily = A.metrics(A.daily_totals(sample, "BTC"))
    empty = daily.filter(utc_day="b", group="kept").row(0, named=True)
    assert empty["quotes"] == 0 and empty["net_per_opportunity_bps"] == 0
    assert empty["fill_rate"] is None and empty["net_per_fill_bps"] is None
    results = A.summarize(daily)
    kept = results.filter(group="kept").row(0, named=True)
    assert (kept["quotes"], kept["fills"], kept["adverse"]) == (2, 1, 0)
    assert kept["net_per_fill_bps"] == -4 and kept["net_per_quote_bps"] == -2
    assert kept["net_per_opportunity_bps"] == pytest.approx(-4 / 6)
    # Day a contributes half its -18 bps. Day b contributes nothing.
    assert kept["random_net_per_opportunity_bps"] == pytest.approx(-9 / 6)
    assert kept["lift_net_bps"] == pytest.approx(5 / 6)
    assert kept["days_beating_random"] == 1
    assert results.filter(group="all")["lift_net_bps"].item() == 0
    assert results.filter(group="skipped")["lift_net_bps"].item() == pytest.approx(-5 / 6)


def test_cli_reproduces_phase4_baseline_without_exporting_orders(tmp_path, monkeypatch):
    ticks = np.arange(-200, 201)
    # Each bid fills after 50 ms. Alternate the direction of the subsequent move.
    mid = 100 + np.where(ticks % 20 >= 10, np.where(ticks % 40 >= 30, 1., -1.), 0.)
    b = pl.DataFrame(dict(ts_ns=CUT + ticks * STEP, bid_px_1=mid - .01, ask_px_1=mid + .01,
                          bid_sz_1=2. + (ticks % 40) / 40, ask_sz_1=np.ones(len(ticks))))
    prints = CUT + np.arange(-22, 23, 2) * SECOND + STEP // 2
    t = pl.DataFrame(dict(ts_ns=prints, exch_ns=prints, trade_id=np.arange(len(prints)),
                          taker_side=["sell"] * len(prints), price=[99.] * len(prints),
                          size=[1.] * len(prints)))
    for kind, df in [("book", b), ("trades", t)]:
        hour = tmp_path / kind / "product=BTC-USD/date=2026-12-01/hour=12"
        hour.mkdir(parents=True)
        df.write_parquet(hour / "part-0.parquet")
    reference, _ = P.replay(tmp_path, "BTC-USD")
    out = tmp_path / "results"
    out.mkdir()
    (out / "passive.zip").write_bytes(b"previous")
    monkeypatch.setattr(sys, "argv", ["avoidance.py", "--data", str(tmp_path), "--output", str(out),
                                      "--products", "BTC-USD"])
    A.main()
    assert (out / "passive.zip").read_bytes() == b"previous"
    with ZipFile(out / "avoidance.zip") as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"avoidance_daily.csv", "avoidance_summary.csv",
                                          "avoidance_models.csv", "avoidance.png"}
        for name in archive.namelist():
            if name.endswith(".csv"):
                assert not {"start", "ts_ns", "trade_id"} & set(pl.read_csv(archive.read(name)).columns)
        result = pl.read_csv(archive.read("avoidance_summary.csv"))
    assert result.height == 9
    assert result.filter(group="kept")["quotes"].n_unique() == 1
    cols = ["queue", "quotes", "fills", "adverse", "markout_1s_bps"]
    assert_frame_equal(reference.filter(policy="aligned").select(cols),
                       result.filter(group="all").select(cols), check_dtypes=False)
