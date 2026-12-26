"""Warning signs a market maker can see just before a trade."""

import numpy as np
import pandas as pd

BURST_MEMORY = 30  # seconds, from scripts/study_bursts.py


def past_sum(values, trades, seconds):
    """Sum of the values over the last seconds, in the same market.

    The trade itself and the trades of the same second are left out:
    the market maker does not know them yet.
    """
    result = pd.Series(0.0, index=trades.index)
    for _, market in trades.groupby("market"):
        ts = market["ts"].to_numpy()
        # Running total: running[i] is the sum of the first i values.
        running = np.concatenate([[0], values.loc[market.index].fillna(0).cumsum()])
        first = np.searchsorted(ts, ts - seconds)
        last = np.searchsorted(ts, ts)
        result.loc[market.index] = running[last] - running[first]
    return result

def past_echo(trades, memory):
    """Echo of the past trades: each one counts 1, then fades away.

    After `memory` seconds, a trade still counts for 37%. The trades of the
    same second are left out, as in past_sum.
    """
    result = pd.Series(0.0, index=trades.index)
    for _, market in trades.groupby("market"):
        times, position, count = np.unique(market["ts"], return_inverse=True, return_counts=True)
        fade = np.exp(-np.diff(times) / memory)
        echo = np.zeros(len(times))
        for i in range(1, len(times)):
            echo[i] = fade[i - 1] * (echo[i - 1] + count[i - 1])
        result.loc[market.index] = echo[position]
    return result



def add_signs(trades):
    """Add three warning signs to each trade.

    volatility  size of the price moves over the last hour, in cents
    imbalance   0 if clients buy as much as they sell, 1 if all go one way
                (last 10 minutes)
    pace        number of trades in the last 10 minutes
    """
    move = 100 * trades["mid"].groupby(trades["market"]).diff()
    volatility = np.sqrt(past_sum(move**2, trades, 3600).clip(lower=0))

    signed = past_sum(trades["direction"] * trades["shares"], trades, 600)
    total = past_sum(trades["shares"], trades, 600)
    imbalance = (signed.abs() / total.where(total > 0.01)).clip(upper=1).fillna(0)

    pace = past_sum(pd.Series(1.0, index=trades.index), trades, 600)
    burst = past_echo(trades, BURST_MEMORY)
    return trades.assign(volatility=volatility, imbalance=imbalance, pace=pace, burst=burst)