"""Find the client (taker) of each trade.

Direction of a trade: +1 if the client buys YES, -1 if the client sells YES.
"""

import numpy as np


def known_direction(fills):
    """Direction of the trades where the client is certain.

    When one client takes several offers at once, its size equals the sum of
    all the others. Trades with only two wallets are left out: both sizes
    are equal, so nothing tells them apart.
    """
    size = fills["yes_size"].abs()
    by_trade = size.groupby(fills["trade"])
    others = by_trade.transform("sum") - size
    is_client = ((size - others).abs() < 0.02) & (by_trade.transform("size") >= 3)

    # Keep the trade only if exactly one wallet fits.
    only_one = is_client.groupby(fills["trade"]).transform("sum") == 1
    clients = fills[is_client & only_one].set_index("trade")
    return np.sign(clients["yes_size"])


def tick_rule(trades):
    """Guess the direction from the last price change in the same market.

    Returns 0 when the price has not changed yet.
    """
    change = trades["price"].round(4).groupby(trades["market"]).diff()
    direction = np.sign(change).replace(0, np.nan)
    return direction.groupby(trades["market"]).ffill().fillna(0)

def client_direction(fills, trades):
    """Use the certain direction when we have it, the tick rule otherwise."""
    direction = tick_rule(trades)
    known = known_direction(fills)
    direction.loc[known.index] = known
    return direction