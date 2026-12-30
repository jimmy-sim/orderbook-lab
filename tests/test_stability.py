"""Daily stability should retain UTC boundaries and conditional hit rates."""

from datetime import datetime, timezone

import polars as pl
import pytest

from orderbook.stability import daily_product


def test_daily_signal_groups_out_of_sample_predictions_by_utc_day(tmp_path):
    day = int(datetime(2026, 11, 24, tzinfo=timezone.utc).timestamp() * 1e9)
    step = 86_400_000_000_000
    rows = pl.DataFrame({
        "ts_ns": [day + i for i in range(4)] + [day + step + i for i in range(4)],
        "horizon": ["fwd_1s"] * 8,
        "model": ["logit"] * 8,
        "pred": [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, 0.0, 1.0],
        "y": [1.0, 2.0, 3.0, 4.0, 1.0, 0.0, 0.0, -1.0],
    })
    path = tmp_path / "predictions.parquet"
    rows.write_parquet(path)

    daily = daily_product(path, "BTC-USD")
    assert daily.height == 2
    assert daily["samples"].to_list() == [4, 4]
    assert daily["rank_ic"][0] == pytest.approx(1.0)
    assert daily["direction_hit"].to_list() == [1.0, 0.0]
    assert daily["flat_share"].to_list() == [0.0, 0.5]
