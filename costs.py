"""Simulate trades from the out-of-sample predictions written by run_all.py.

Each test fold uses a cutoff on absolute scores from earlier test folds.
The first fold only supplies scores. Each trade blocks new entries for the
nominal horizon. Its signed mid-price return and exit spread come from the
forward label, which counts observations and can span short recording gaps.

A taker pays half the spread at each end. The optimistic maker calculation
adds those half-spreads and assumes both orders fill. passive.py tests
alternative fill assumptions. Both calculations charge a fee on each leg.

FEE_TIERS are hypothetical rates per side, in percent of notional. The
reference scenario is used for the net columns in cost_trades.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

RESULTS = Path(__file__).parent / "results"
EXAMPLE_TRADES = Path(__file__).parent / "examples" / "demo_results" / "cost_trades.csv"

# (name, maker %, taker %)  -- per side, as a percent of notional
FEE_TIERS = [
    ("retail high (1.20/0.60)", 0.60, 1.20),
    ("US entry 2026 (0.90/0.50)", 0.50, 0.90),
    ("retail typical (0.60/0.40)", 0.40, 0.60),
    ("mid tier (0.25/0.15)", 0.15, 0.25),
    ("high volume (0.05/0.00)", 0.00, 0.05),
    ("zero fees", 0.00, 0.00),
]
REFERENCE = "retail typical (0.60/0.40)"
MIN_TRADES = 30
TOP_Q = (1.0, 0.10, 0.01, 0.001)  # trade on all / top 10% / top 1% / top 0.1% of |prediction|


def pct_to_bps(x: float) -> float:
    return x * 100.0


def simulate(ts_ns: np.ndarray, pred: np.ndarray, fold: np.ndarray, horizon_s: float,
             top_q: float) -> np.ndarray:
    """Indices of rows where a trade is opened (no overlap, no look-ahead threshold)."""
    order = np.argsort(ts_ns, kind="stable")
    ts_ns, pred, fold = ts_ns[order], pred[order], fold[order]
    a = np.abs(pred)
    thr = np.full(len(a), np.inf)
    for k in np.unique(fold):
        past = a[fold < k]
        if len(past):
            thr[fold == k] = np.quantile(past, 1 - top_q) if top_q < 1 else 0.0
    cand = np.flatnonzero(a > thr)
    hold = int(horizon_s * 1e9)
    opened, free_at = [], -1
    for i in cand:
        if ts_ns[i] >= free_at:
            opened.append(i)
            free_at = ts_ns[i] + hold
    return order[np.array(opened, dtype=int)]


def trade_table(preds: pl.DataFrame) -> pl.DataFrame:
    """One row per (horizon, model, top_q): trade count and average economics in bp."""
    out = []
    for (horizon, model), g in preds.group_by(["horizon", "model"], maintain_order=True):
        h = float(horizon.removeprefix("fwd_").removesuffix("s"))
        ts, p, y = g["ts_ns"].to_numpy(), g["pred"].to_numpy(), g["y"].to_numpy()
        fold = g["fold"].to_numpy()
        sp = (g["spread_bps"].to_numpy() + g["spread_exit_bps"].to_numpy()) / 2
        traded_days = (ts[fold > 0].max() - ts[fold > 0].min()) / 8.64e13 if (fold > 0).any() else np.nan
        for q in TOP_Q:
            idx = simulate(ts, p, fold, h, q)
            if len(idx) == 0:
                continue
            gross = np.sign(p[idx]) * y[idx]
            spread = sp[idx]
            row = {
                "horizon": horizon, "model": model, "top_q": q, "trades": len(idx),
                "trades_per_day": len(idx) / traded_days if traded_days else np.nan,
                "hit": float((gross > 0).sum() / max((gross != 0).sum(), 1)),
                "gross_bps": float(gross.mean()),
                "spread_bps": float(spread.mean()),
                "breakeven_taker_fee_bps": float((gross - spread).mean() / 2),
                "breakeven_maker_fee_bps": float((gross + spread).mean() / 2),
            }
            for name, maker, taker in FEE_TIERS:
                if name == REFERENCE:
                    row["taker_net_bps"] = float((gross - spread - 2 * pct_to_bps(taker)).mean())
                    row["maker_net_bps_optimistic"] = float((gross + spread - 2 * pct_to_bps(maker)).mean())
            out.append(row)
    return pl.DataFrame(out)


def fee_grid(trades: pl.DataFrame) -> pl.DataFrame:
    """Average net bp per trade under every fee tier, for the best row of each horizon
    (highest gross edge per trade with at least 30 trades)."""
    rows = []
    for (horizon,), g in trades.filter(pl.col("trades") >= MIN_TRADES).group_by(["horizon"], maintain_order=True):
        best = g.sort("gross_bps", descending=True).row(0, named=True)
        for name, maker, taker in FEE_TIERS:
            rows.append({
                "horizon": horizon, "model": best["model"], "top_q": best["top_q"],
                "gross_bps": best["gross_bps"], "tier": name,
                "taker_net_bps": best["gross_bps"] - best["spread_bps"] - 2 * pct_to_bps(taker),
                "maker_net_bps_optimistic": best["gross_bps"] + best["spread_bps"] - 2 * pct_to_bps(maker),
            })
    return pl.DataFrame(rows)


def compare_settings(trades: pl.DataFrame, fee_bps: float) -> pl.DataFrame:
    """Select each market's best gross and after-spread settings in hindsight."""
    eligible = (
        trades.filter(pl.col("trades") >= MIN_TRADES)
        .with_columns(after_spread_bps=pl.col("gross_bps") - pl.col("spread_bps"))
        .with_columns(net_bps=pl.col("after_spread_bps") - 2 * fee_bps)
    )
    rows = []
    for metric in ("gross_bps", "after_spread_bps"):
        best = eligible.sort(metric, descending=True).unique("product", keep="first")
        rows.append(best.with_columns(selected_by=pl.lit(metric)))
    return pl.concat(rows).sort("product", maintain_order=True).select(
        "product", "selected_by", "horizon", "model", "top_q", "trades",
        "gross_bps", "spread_bps", "after_spread_bps", "net_bps",
    )


def run(product: str, results: Path = RESULTS) -> tuple[pl.DataFrame, pl.DataFrame]:
    preds = pl.read_parquet(results / f"predictions_{product}.parquet")
    t = trade_table(preds).with_columns(product=pl.lit(product))
    g = fee_grid(t).with_columns(product=pl.lit(product)) if t.height else pl.DataFrame()
    return t, g


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare simulated trading costs.")
    parser.add_argument("product", nargs="?", default="BTC-USD")
    parser.add_argument("--example", action="store_true", help="use the bundled trade summary")
    args = parser.parse_args()
    if args.example:
        trades = pl.read_csv(EXAMPLE_TRADES).filter(product=args.product)
        if trades.is_empty():
            parser.error(f"no bundled results for {args.product}")
        fee = min(pct_to_bps(taker) for _, _, taker in FEE_TIERS if taker > 0)
        print(f"{args.product} · simulated mean basis points per trade · {fee:g} bp fee per side")
        for row in compare_settings(trades, fee).iter_rows(named=True):
            horizon = row["horizon"].removeprefix("fwd_")
            print(f"{horizon:>3} ({row['model']}, top {row['top_q']:.1%} cutoff, {row['trades']:,} trades)  "
                  f"{row['gross_bps']:.2f} gross  {row['after_spread_bps']:.2f} after spread  "
                  f"{row['net_bps']:.2f} after fees")
    else:
        t, g = run(args.product)
        with pl.Config(tbl_rows=100, tbl_cols=20, float_precision=3, tbl_width_chars=220):
            print(t)
            print(g)
