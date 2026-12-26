"""Turn the raw files into clean data."""

import pandas as pd

from pmm.data import (
    convert_to_yes,
    drop_copies,
    keep_balanced,
    load_fills,
    load_tokens,
    simplify,
    load_events,
    load_ticks,
)

MARKETS = "data/raw/markets.csv.gz"

fills = load_fills("data/raw/fills.csv.gz")
print(f"Raw rows:      {len(fills):>9,}")

fills = drop_copies(fills)
print(f"Unique rows:   {len(fills):>9,}")

fills = convert_to_yes(fills, load_tokens(MARKETS))
fills = keep_balanced(fills)
print(f"Balanced rows: {len(fills):>9,}")

markets = pd.read_csv(MARKETS)
clean = simplify(fills, markets)
print(f"Trades:        {clean['trade'].nunique():>9,}")
print(f"Markets:       {clean['market'].nunique():>9,}")
print(f"Wallets:       {clean['wallet'].nunique():>9,}")

clean.to_parquet("data/clean/fills.parquet", index=False)
markets["event"] = markets["condition_id"].map(load_events("data/raw/markets.top500.jsonl.gz"))
markets["tick"] = markets["condition_id"].map(load_ticks("data/raw/markets.top500.jsonl.gz"))
markets[["condition_id", "question", "event", "tick"]].to_csv("data/clean/markets.csv", index_label="market")
print(clean.head(4).to_string())