"""How many trades are triggered by an earlier trade?"""

import numpy as np
import pandas as pd

from pmm.hawkes import fit_hawkes

BLOCK = 7200  # the background pace can change every 2 hours
LOCKED = pd.Timestamp("2026-01-25").timestamp()  # kept for the final test

trades = pd.read_parquet("data/clean/trades.parquet")
usual_price = trades.groupby("market")["price"].transform("median")
trades = trades[usual_price.between(0.05, 0.95) & (trades["ts"] < LOCKED)]

rng = np.random.default_rng(0)
rows = []
for market, group in trades.groupby("market"):
    times = np.unique(group["ts"])
    if len(times) < 300:
        continue
    triggered, memory = fit_hawkes(times, BLOCK)

    # Same number of trades in each block, but placed at random inside it.
    start = times[0] + BLOCK * ((times - times[0]) // BLOCK)
    random_times = np.sort(start + rng.uniform(0, BLOCK, len(times)))
    by_chance, _ = fit_hawkes(random_times, BLOCK)
    rows.append({"triggered": triggered, "memory": memory, "by_chance": by_chance})

result = pd.DataFrame(rows)
print(f"Markets: {len(result)}")
print(result.quantile([0.25, 0.5, 0.75]).round(2).to_string())
print(f"More bursts than by chance: {(result['triggered'] > result['by_chance']).mean():.0%} of the markets")