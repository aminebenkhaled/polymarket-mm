"""How often is the tick rule right, when we know the answer?"""

import pandas as pd

from pmm.data import group_trades
from pmm.taker import known_direction, tick_rule

fills = pd.read_parquet("data/clean/fills.parquet")
trades = group_trades(fills)
truth = known_direction(fills)
print(f"Trades:                {len(trades):>8,}")
print(f"Client known for sure: {len(truth):>8,} ({len(truth) / len(trades):.0%})")

guess = tick_rule(trades).loc[truth.index]
has_guess = guess != 0
right = (guess == truth)[has_guess]
print(f"Tick rule is right:    {right.mean():>8.1%}")