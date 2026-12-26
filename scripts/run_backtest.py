"""Compare our three market makers on real trades.

usage: python scripts/run_backtest.py          days 22 to 24, to develop
       python scripts/run_backtest.py --final  day 25, to run only once
"""

import sys

import pandas as pd

from pmm.backtest import SERVED, replay
from pmm.markout import add_mid, add_mid_before
from pmm.signs import add_signs
from pmm.stats import margin
from pmm.strategy import FIXED, WIDEN, WIDEN_AND_LEAN

STRATEGIES = {"FIXED": FIXED, "WIDEN": WIDEN, "WIDEN_AND_LEAN": WIDEN_AND_LEAN}
START, END = ("2026-01-25", "2026-01-26") if "--final" in sys.argv else ("2026-01-22", "2026-01-25")

trades = pd.read_parquet("data/clean/trades.parquet")
trades = add_signs(add_mid_before(add_mid(trades)))
trades = trades[trades["mid_before"].between(0.05, 0.95)]
trades = trades[trades["ts"].between(pd.Timestamp(START).timestamp(), pd.Timestamp(END).timestamp() - 1)]

markets = pd.read_csv("data/clean/markets.csv", index_col="market")
groups = {market: group for market, group in trades.groupby("market")}
print(f"From {START} to {END}: {len(trades):,} trades, {len(groups)} markets")

for rule, served in SERVED.items():
    rows, final = [], {}
    for name, strategy in STRATEGIES.items():
        changes, last, shares = [], {}, 0
        for market, group in groups.items():
            gains, traded = replay(group, strategy, markets.loc[market, "tick"], **served)
            change = pd.Series(gains, index=group["ts"]).diff()
            change.iloc[0] = gains[0]
            changes.append(change)
            last[market] = gains[-1]
            shares += traded

        # Total gain through time, all markets together.
        total = pd.concat(changes).sort_index(kind="stable").cumsum()
        final[name] = pd.Series(last)
        rows.append({
            "strategy": name,
            "gain $": total.iloc[-1],
            "worst drop $": (total.cummax() - total).max(),
            "worst market $": final[name].min(),
            "cents per share": 100 * total.iloc[-1] / shares,
        })
    print(f"\n{rule.upper()}")
    print(pd.DataFrame(rows).set_index("strategy").round(2).to_string())

    # Is the difference with FIXED solid, or luck?
    for name in ["WIDEN", "WIDEN_AND_LEAN"]:
        gap = final[name] - final["FIXED"]
        low, high = margin(gap, markets.loc[gap.index, "event"])
        print(f"{name} - FIXED, per market: {gap.mean():+.2f} $ ({low:+.2f} to {high:+.2f})")