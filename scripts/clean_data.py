"""Turn the raw files into clean data."""

from pmm.data import convert_to_yes, drop_copies, load_fills, load_tokens

fills = load_fills("data/raw/fills.csv.gz")
print(f"Raw rows:        {len(fills):>9,}")

fills = drop_copies(fills)
print(f"Unique rows:     {len(fills):>9,}")

tokens = load_tokens("data/raw/markets.csv.gz")
fills = convert_to_yes(fills, tokens)

# In each trade, the YES bought must equal the YES sold.
total = fills.groupby(["tx_hash", "condition_id"])["yes_size"].sum()
balanced = total.abs() < 0.02
print(f"Trades:          {len(total):>9,}")
print(f"Balanced trades: {balanced.mean():>9.1%}")