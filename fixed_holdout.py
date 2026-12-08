"""Predeclared, unfitted signal for data recorded after December 1, 2026.

The rule is the sign and magnitude of top-of-book imbalance (imb_1), evaluated
against the one-second future mid-price return. No parameter is fitted or
selected using post-cutoff observations. Daily rows are descriptive because
neighboring 100 ms samples are highly correlated.
"""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl

# Set on 2026-12-01 07:52 UTC, before this cutoff and before its data was seen.
CUTOFF_UTC = "2026-12-01T12:00:00Z"
CUTOFF_NS = int(datetime(2026, 12, 1, 12, tzinfo=timezone.utc).timestamp()) * 1_000_000_000


def daily(df: pl.DataFrame, product: str, cutoff_ns: int = CUTOFF_NS) -> pl.DataFrame:
    valid = (
        df.filter(pl.col("ts_ns") > cutoff_ns)
        .select("ts_ns", "imb_1", "fwd_1s")
        .drop_nulls()
        .filter(pl.col("imb_1").is_finite() & pl.col("fwd_1s").is_finite())
        .with_columns(pl.col("ts_ns").cast(pl.Datetime("ns", "UTC")).dt.date().alias("utc_day"))
    )
    return (
        valid.group_by("utc_day")
        .agg(
            pl.len().alias("samples"),
            pl.corr("imb_1", "fwd_1s", method="spearman").alias("rank_ic"),
            ((pl.col("imb_1") * pl.col("fwd_1s")) > 0)
            .filter((pl.col("imb_1") != 0) & (pl.col("fwd_1s") != 0))
            .mean().alias("direction_hit"),
            (pl.col("fwd_1s") == 0).mean().alias("flat_share"),
        )
        .with_columns(product=pl.lit(product), cutoff_utc=pl.lit(CUTOFF_UTC))
        .select("product", "utc_day", "samples", "rank_ic", "direction_hit", "flat_share", "cutoff_utc")
        .sort("utc_day")
    )
