"""How much does the market maker earn, and how much is left later?"""

import pandas as pd

from pmm.markout import add_mid, markout

HORIZONS = {"at trade": 0, "1 min": 60, "10 min": 600, "1 hour": 3600}

trades = add_mid(pd.read_parquet("data/clean/trades.parquet"))

# Leave out the markets that are almost decided.
usual_price = trades.groupby("market")["price"].transform("median")
trades = trades[usual_price.between(0.05, 0.95)]

for name, seconds in HORIZONS.items():
    trades[name] = markout(trades, seconds)

# Compare the same trades at every horizon.
trades = trades.dropna(subset=list(HORIZONS))
print(f"Markets: {trades['market'].nunique():,}   Trades: {len(trades):,}")

result = pd.DataFrame({
    "all trades": trades[list(HORIZONS)].mean(),
    "certain only": trades.loc[trades["wallets"] >= 3, list(HORIZONS)].mean(),
})
print(result.round(2).to_string())