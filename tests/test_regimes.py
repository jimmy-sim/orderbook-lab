from datetime import date
from zipfile import ZipFile
import sys

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from orderbook import features as F
from orderbook import regimes as R
from orderbook.fixed_holdout import CUTOFF_NS

STEP = F.STEP_MS * F.NS


def book():
    ticks = pl.Series(range(800))
    px = 100 + (ticks % 11) * 0.01
    return pl.DataFrame({
        "ts_ns": CUTOFF_NS + (ticks - 400) * STEP,
        "bid_px_1": px, "ask_px_1": px + 0.01,
        "bid_sz_1": 1.0 + ticks % 7, "ask_sz_1": 1.0 + ticks % 3,
    })


def test_phase_one_equivalence_on_continuous_grid():
    b = book()
    full = b.with_columns(
        pl.lit(1.0).alias(f"{side}_sz_{i}") for side in ("bid", "ask") for i in range(2, 11)
    )
    cols = ["imb_1", "rv_30s", "fwd_1s"]
    assert_frame_equal(R.observations(b).select(cols), F.build(full).select(cols))


@pytest.mark.parametrize("missed_tick", [True, False])
def test_regime_windows_break_on_missing_tick_or_resync(missed_tick):
    b = book()
    resyncs = [(CUTOFF_NS - 10, CUTOFF_NS)]
    if missed_tick:
        b = b.with_columns(pl.when(pl.col("ts_ns") >= CUTOFF_NS)
                           .then(pl.col("ts_ns") + STEP).otherwise(pl.col("ts_ns")).alias("ts_ns"))
        resyncs = []
    out = R.observations(b, resyncs)
    assert out["fwd_1s"][389] is not None
    assert out["fwd_1s"][390] is None
    assert out["rv_30s"][699] is None
    assert out["rv_30s"][700] is not None


def test_calibration_excludes_cutoff_and_later_data():
    df = R.observations(book())
    scored, limits = R.classify(df, "BTC-USD")
    assert limits["calibration_samples"].to_list() == [100, 100]
    assert scored.height == 389  # skip the cutoff and last ten ticks
    altered = df.with_columns(
        pl.when(pl.col("ts_ns") >= CUTOFF_NS).then(1e6).otherwise(pl.col(c)).alias(c)
        for c in R.LEVELS
    ).with_columns(pl.lit(0.0).alias("fwd_1s"))
    _, other = R.classify(altered, "BTC-USD")
    assert_frame_equal(limits, other)
    with pytest.raises(ValueError, match="before and scored rows after"):
        R.classify(df.tail(100), "BTC-USD")


def test_utc_boundaries_and_threshold_ties():
    hours = [-4, -3, -2, -1, 0, 1, 6, 12, 18]
    df = pl.DataFrame({
        "ts_ns": [CUTOFF_NS + h * 3_600_000_000_000 for h in hours],
        "rv_30s": [1., 2., 3., 4., 5., 2., 3., 4., 1.],
        "depth": [1.] * 9, "imb_1": [0.5] * 9, "fwd_1s": [0.] * 9,
    })
    scored, _ = R.classify(df, "BTC-USD")
    assert scored["utc_hour"].to_list() == [2, 3, 0, 1]
    assert scored["rv_30s"].to_list() == [0, 1, 2, 0]
    assert scored["depth"].to_list() == [0] * 4
    assert scored["utc_day"][2] == date(2026, 12, 2)


def test_daily_metrics_exclude_undefined_correlations_and_flat_directions():
    df = pl.DataFrame({
        "utc_day": [date(2026, 12, 2)] * 4 + [date(2026, 12, 3)] * 2,
        "imb_1": [-1., 0., 0.3, 1., -1., 1.], "fwd_1s": [-1., 0., 0., 1., 0., 0.],
        "rv_30s": [0] * 6, "depth": [1] * 6, "utc_hour": [2] * 6,
    })
    daily = R.daily_scores(df, "BTC-USD")
    assert daily.height == 6
    assert daily["direction_hit"].to_list() == [1.0, None] * 3
    assert daily["flat_share"].to_list() == [0.5, 1.0] * 3
    summary = R.summarize(daily)
    assert summary["samples"].to_list() == [6] * 3
    assert summary["days_with_ic"].to_list() == [1] * 3
    assert summary["median_ic"][0] == pytest.approx(0.9486833)


def test_report_from_local_book_only(tmp_path, monkeypatch):
    path = tmp_path / "book/product=BTC-USD/date=2026-12-01/hour=12"
    path.mkdir(parents=True)
    book().reverse().write_parquet(path / "part-1.parquet")
    book().head(10).write_parquet(path / "part-2.parquet")
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["regimes.py", "--data", str(tmp_path),
                                      "--output", str(out), "--products", "BTC-USD"])
    R.main()
    with ZipFile(out / "regimes.zip") as archive:
        assert set(archive.namelist()) == {"regime_daily.csv", "regime_summary.csv",
                                           "regime_thresholds.csv", "regimes.png"}
        assert archive.testzip() is None
        summary = pl.read_csv(archive.read("regime_summary.csv"))
        assert summary.group_by("dimension").agg(pl.col("samples").sum())["samples"].to_list() == [389] * 3
