"""Measure what the market maker earns on each trade."""

import numpy as np
import pandas as pd


def add_mid(trades):
    """Add the middle price: halfway between the last buy and the last sell.

    There is no order book in the data. The last client who bought shows the
    selling price, and the last client who sold shows the buying price.
    """
    market = trades["market"]
    buys = trades["price"].where(trades["direction"] > 0)
    sells = trades["price"].where(trades["direction"] < 0)
    last_buy = buys.groupby(market).ffill()
    last_sell = sells.groupby(market).ffill()
    return trades.assign(mid=(last_buy + last_sell) / 2)


def markout(trades, seconds):
    """Gain of the market maker in cents per share, some seconds later.

    The trades must be in time order. The result is empty (NaN) when the
    market has no data that far ahead.
    """
    later = pd.DataFrame({"market": trades["market"], "ts": trades["ts"] + seconds})
    mids = trades[["market", "ts", "mid"]].dropna()
    future_mid = pd.merge_asof(later, mids, on="ts", by="market")["mid"].to_numpy()

    last_ts = trades.groupby("market")["ts"].transform("max")
    future_mid = np.where(later["ts"] <= last_ts, future_mid, np.nan)
    return 100 * trades["direction"] * (trades["price"] - future_mid)



def add_mid_before(trades):
    """Add the middle price known just before each trade (earlier seconds only)."""
    mids = trades[["market", "ts", "mid"]].dropna()
    before = pd.merge_asof(
        trades[["market", "ts"]], mids, on="ts", by="market", allow_exact_matches=False
    )
    return trades.assign(mid_before=before["mid"].to_numpy())