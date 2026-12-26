"""Clean the raw Polymarket fills."""
import gzip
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

def keep_balanced(fills):
    """Drop the trades where the YES bought and the YES sold do not match."""
    total = fills.groupby(["tx_hash", "condition_id"])["yes_size"].transform("sum")
    return fills[total.abs() < 0.02]


def simplify(fills, markets):
    """Keep the useful columns, in time order, with short numbers as ids."""
    # The API returns the newest trades first: flip to get the oldest first.
    fills = fills.iloc[::-1].sort_values("ts", kind="stable")
    market_number = {name: number for number, name in enumerate(markets["condition_id"])}
    return pd.DataFrame({
        "ts": fills["ts"],
        "trade": fills.groupby(["tx_hash", "condition_id"], sort=False).ngroup(),
        "market": fills["condition_id"].map(market_number),
        "wallet": pd.factorize(fills["wallet"])[0],
        "yes_price": fills["yes_price"].round(6),
        "yes_size": fills["yes_size"],
        "usd": fills["price"] * fills["size"],
    }).reset_index(drop=True)

def group_trades(fills):
    """One row per trade: time, market, average price, shares and wallets."""
    shares = fills["yes_size"].abs()
    fills = fills.assign(shares=shares, value=fills["yes_price"] * shares)
    trades = fills.groupby("trade").agg(
        ts=("ts", "first"),
        market=("market", "first"),
        value=("value", "sum"),
        shares=("shares", "sum"),
        wallets=("wallet", "size"),
    )
    trades["price"] = trades["value"] / trades["shares"]
    trades["shares"] /= 2  # each share is counted once bought and once sold
    return trades.drop(columns="value")


def load_events(path):
    """Say which event each market is about: {condition_id: event}."""
    events = {}
    with gzip.open(path, "rt") as file:
        for line in file:
            market = json.loads(line)
            event = market["events"]
            if isinstance(event, str):
                event = json.loads(event)
            events[market["conditionId"]] = event[0]["slug"] if event else market["slug"]
    return events


def load_ticks(path):
    """Smallest price step of each market, in cents: {condition_id: tick}."""
    with gzip.open(path, "rt") as file:
        markets = [json.loads(line) for line in file]
    return {market["conditionId"]: 100 * float(market["orderPriceMinTickSize"]) for market in markets}