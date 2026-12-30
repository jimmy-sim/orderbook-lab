"""The fixed signal uses only observations after its declared cutoff."""

from datetime import datetime, timezone

import polars as pl
import pytest

from orderbook.fixed_holdout import daily


def test_fixed_rule_excludes_prior_data_and_keeps_utc_days_separate():
    cutoff = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()) * 1_000_000_000
    day = 86_400_000_000_000
    df = pl.DataFrame({
        "ts_ns": [cutoff, cutoff + 1, cutoff + 2, cutoff + 3,
                  cutoff + day + 1, cutoff + day + 2, cutoff + day + 3],
        "imb_1": [-1.0, -2.0, -1.0, 2.0, -1.0, 1.0, 0.0],
        "fwd_1s": [100.0, -2.0, -1.0, 2.0, 1.0, 0.0, 0.0],
    })

    out = daily(df, "BTC-USD", cutoff_ns=cutoff)
    assert out["samples"].to_list() == [3, 3]
    assert out["rank_ic"][0] == pytest.approx(1.0)
    assert out["direction_hit"].to_list() == [1.0, 0.0]
    assert out["flat_share"].to_list() == [0.0, 2 / 3]
