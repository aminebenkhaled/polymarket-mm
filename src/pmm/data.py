"""Clean the raw Polymarket fills."""

import pandas as pd

COLUMNS = ["ts", "condition_id", "asset_id", "price", "size", "tx_hash", "wallet", "side"]


def load_fills(path):
    """Read the raw file: one row per wallet in each trade."""
    return pd.read_csv(path, usecols=COLUMNS, dtype={"asset_id": str})


def drop_copies(fills):
    """Keep each row once.

    The API returns its last page again and again, so the same row often
    appears 14 times in the raw file.
    """
    return fills.drop_duplicates(ignore_index=True)