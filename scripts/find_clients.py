"""Save one row per trade, with the direction of the client."""

import pandas as pd

from pmm.data import group_trades
from pmm.taker import client_direction

fills = pd.read_parquet("data/clean/fills.parquet")
trades = group_trades(fills)
trades["direction"] = client_direction(fills, trades)

unknown = trades["direction"] == 0
print(f"Trades:         {len(trades):>8,}")
print(f"No direction:   {unknown.sum():>8,}")
trades = trades[~unknown]
print(f"Clients buying: {(trades['direction'] > 0).mean():>8.1%}")

trades.to_parquet("data/clean/trades.parquet")
print(trades.head(3).to_string())