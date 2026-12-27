# Passive entry replay

**Question.** When a one-second imbalance forecast looks promising, how often could a small resting order fill, and how much would remain after a market exit?

This is an exploratory replay of the same period used in Phases 2 and 3. The primary comparison uses the displayed queue, the aligned policy and the high-volume fee scenario (0 bps maker, 5 bps taker). The opposite policy, front and through models, and other fee tiers are sensitivity checks.

## Order schedule

- Start at each even UTC second strictly after December 1, 2026 at 12:00 UTC. Compare independent bids and asks at the initial best prices. Each policy submits one order. Skip equal sizes.
- A larger bid queue selects a bid for the aligned policy and an ask for the opposite policy. A larger ask queue reverses the choices. The order stays at its original limit price. The initial queue estimate decreases only as trades execute.
- Consider trades strictly after submission and strictly before expiry one second later. Both the local receipt timestamp and the exchange timestamp must lie inside the window. This excludes delayed pre-submission trades. Clock differences and network delays can also exclude genuine matches.
- A sell initiated by a taker can fill a bid. A taker buy can fill an ask. A quote disappearing by itself provides no evidence of execution. The [three models](../README.md#phase-4--can-a-passive-order-capture-the-spread) use the first qualifying trade and assign the original limit price even on a trade through it.
- Take the first 100 ms book sample at or after local receipt of the fill as the markout reference. Exit ten ticks later at the best bid for a long or the best ask for a short. This schedule prevents positions from overlapping within a policy. The two policies are separate experiments.

For example, suppose a bid at 100 USD has 2 BTC ahead. A sale of 1 BTC at that price triggers the front model. Another 1 BTC exactly consumes the visible queue. A further sale at 100 USD triggers the displayed model. The through model waits for a sale below 100 USD. All trades must occur within the resting window.

## Coverage

The replay reads one UTC date at a time, deduplicates snapshots by scheduled time and trades by ID, and sorts by local time. It uses a common sample across all policies and queue assumptions. Coverage filters are retrospective data quality checks. They never select a side or change an order price.

| Column in `passive_coverage.csv` | Meaning |
|---|---|
| `scheduled` | Observed snapshots at potential submission times |
| `book_excluded` | Missing 100 ms tick, invalid quote or size, logged book resync, or incomplete two-second window within the date |
| `tape_excluded` | No trade at or before submission or at or after expiry that day, or a break in consecutive trade IDs between those prints |
| `balanced` | Remaining observations with equal bid and ask sizes |
| `eligible` | Remaining submissions per policy and queue model |

The last four counts sum to the first. A quiet second bracketed by consecutive trades counts as an opportunity with no fill. Whole periods with no book snapshots never enter the schedule.

## Interpreting the output

`passive_daily.csv` reports counts and means by date. `passive_summary.csv` pools counts and weights per-fill means by the number of fills. A group without fills has an undefined per-fill return.

The replay uses signed log changes in basis points. Positive values favor the position. The two half-spread terms are reported as positive magnitudes.

```text
before fees = entry half-spread + signed drift to the fill reference
              + signed one-second markout − exit half-spread
net per fill = before fees − maker fee − taker fee
net per quote = total net return across fills / submitted quotes
```

The drift includes any move between the trade and the next 100 ms snapshot. The markout starts at that snapshot. `adverse_share` counts the fraction of fills with a strictly negative markout. `passive_fees.csv` applies the six scenarios in [costs.py](../costs.py). The chart in `passive.png` shows the fill rate, markout and return before fees.

The replay assumes a negligible order size, immediate placement and cancellation, no impact and an available short position. It cannot reconstruct queue priority, hidden size or cancellations. It omits inventory management, borrowing, partial fills and latency beyond the recorded timestamps. Different queue assumptions change which trades fill. A higher fill rate can coincide with worse returns. The entry schedule and exit time differ from Phase 3, so changes in average return cannot be attributed solely to passive execution.
