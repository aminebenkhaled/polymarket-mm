"""Clean the raw Polymarket fills."""
import json

import numpy as np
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


def load_tokens(path):
    """Say which shares are YES: {asset_id: True for YES, False for NO}."""
    tokens = {}
    for text in pd.read_csv(path)["clob_token_ids"]:
        yes, no = json.loads(json.loads(text))
        tokens[yes] = True
        tokens[no] = False
    return tokens


def convert_to_yes(fills, tokens):
    """Express every fill in terms of the YES share.

    Buying NO at 0.51 is the same as selling YES at 0.49, because a YES and
    a NO together are always worth 1 dollar.

    Adds two columns:
    yes_price  price of one YES share
    yes_size   positive if the wallet buys YES, negative if it sells YES
    """
    unknown = ~fills["asset_id"].isin(tokens.keys())
    if unknown.any():
        raise ValueError(f"{unknown.sum()} fills have an unknown asset_id")

    is_yes = fills["asset_id"].map(tokens).astype(bool)
    buys_yes = (fills["side"] == "BUY") == is_yes
    return fills.assign(
        yes_price=np.where(is_yes, fills["price"], 1 - fills["price"]),
        yes_size=np.where(buys_yes, fills["size"], -fills["size"]),
    )