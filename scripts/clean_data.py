"""Turn the raw files into clean data."""

from pmm.data import drop_copies, load_fills

fills = load_fills("data/raw/fills.csv.gz")
print(f"Raw rows:    {len(fills):>9,}")

clean = drop_copies(fills)
print(f"Unique rows: {len(clean):>9,}")
print(f"Copies:      {1 - len(clean) / len(fills):>9.0%}")