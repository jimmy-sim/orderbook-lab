from datetime import date
import sys
from zipfile import ZipFile

import polars as pl
import pytest

from orderbook import interaction as I
from orderbook.fixed_holdout import CUTOFF_NS


def test_scores_use_joint_groups_and_keep_undefined_ic_null():
    scored = pl.DataFrame({
        "utc_day": [date(2026, 12, 2)] * 27,
        "rv_30s": [i // 9 for i in range(27)],
        "depth": [i // 3 % 3 for i in range(27)],
        "imb_1": [-1., 0., 1.] * 9,
        "fwd_1s": [1., 0., -1., 0., 0., 0., -1., 0., 1.] * 3,
    })
    cells = I.daily_cells(scored, "BTC-USD")
    assert cells.height == 9
    assert cells["samples"].sum() == scored.height
    assert cells["rank_ic"].to_list() == [-1., None, 1.] * 3
    assert cells["direction_hit"].to_list() == [0., None, 1.] * 3
    pairs = I.daily_comparisons(cells)
    assert pairs.filter(measure="depth_gap")["delta_ic"].to_list() == [2.] * 3
    assert pairs.filter(measure="interaction")["delta_ic"].to_list() == [0.] * 3


def test_missing_cells_cannot_pair_across_dates_products_or_bands():
    cells = pl.DataFrame({
        "product": ["BTC", "ETH", "BTC", "BTC", "BTC"],
        "utc_day": [1, 1, 2, 2, 2],
        "volatility": ["quiet", "quiet", "quiet", "volatile", "volatile"],
        "depth": ["thin", "deep", "deep", "thin", "deep"],
        "rank_ic": [0.1, 0.2, 0.2, 0.1, None],
        "samples": [I.ONE_HOUR] * 5,
    })
    pairs = I.daily_comparisons(cells)
    assert pairs.height == 18
    assert pairs["delta_ic"].null_count() == 18
    summary = I.summarize(pairs)
    assert summary["paired_days"].sum() == 0
    assert summary["median_delta_ic"].null_count() == summary.height


def test_interaction_subtracts_same_day_gaps_before_summarizing():
    rows = []
    # Day 3 has no quiet observations. Day 2 misses the one-hour floor by one tick.
    for day, quiet, volatile in [(1, 0.1, 0.4), (2, 0.3, 0.2), (3, None, 0.8)]:
        for band, gap in [("quiet", quiet), ("volatile", volatile)]:
            if gap is None:
                continue
            for depth, ic in [("deep", gap + 0.1), ("thin", 0.1)]:
                short = day == 2 and band == "quiet" and depth == "thin"
                rows.append(dict(product="BTC", utc_day=day, volatility=band,
                                 depth=depth, rank_ic=ic, samples=I.ONE_HOUR - int(short)))
    pairs = I.daily_comparisons(pl.DataFrame(rows))
    changes = pairs.filter(comparison="volatile - quiet")
    assert changes["delta_ic"][:2].to_list() == pytest.approx([0.3, -0.1])
    assert changes["delta_ic"][2] is None
    row = I.summarize(changes).row(0, named=True)
    assert row["paired_days"] == 2 and row["positive_days"] == 1
    assert row["median_delta_ic"] == pytest.approx(0.1)
    assert row["days_1h"] == row["positive_days_1h"] == 1
    assert row["median_delta_ic_1h"] == pytest.approx(0.3)


def test_cli_writes_only_aggregate_outputs_and_preserves_phase_two(tmp_path, monkeypatch):
    path = tmp_path / "book/product=BTC-USD/date=2026-12-01/hour=12"
    path.mkdir(parents=True)
    i = pl.Series(range(800))
    px = 100 + i % 7 * 0.01
    pl.DataFrame({
        "ts_ns": CUTOFF_NS + (i - 400) * 100_000_000,
        "bid_px_1": px, "ask_px_1": px + 0.01,
        "bid_sz_1": 1.0 + i % 13, "ask_sz_1": 1.0 + i % 5,
    }).write_parquet(path / "part-1.parquet")
    out = tmp_path / "results"
    out.mkdir()
    (out / "regimes.zip").write_bytes(b"previous")
    monkeypatch.setattr(sys, "argv", ["interaction.py", "--data", str(tmp_path),
                                      "--output", str(out), "--products", "BTC-USD"])
    I.main()
    assert (out / "regimes.zip").read_bytes() == b"previous"
    with ZipFile(out / "interaction.zip") as archive:
        assert set(archive.namelist()) == {"interaction_cells.csv", "interaction_daily.csv",
                                          "interaction_summary.csv", "interaction_thresholds.csv",
                                          "interaction.png"}
        assert archive.testzip() is None
        cells = pl.read_csv(archive.read("interaction_cells.csv"))
        assert cells["samples"].sum() == 389
        assert pl.read_csv(archive.read("interaction_summary.csv")).height == 6
