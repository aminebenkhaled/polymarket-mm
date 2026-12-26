"""Replay the past with our own market maker."""

import numpy as np

from pmm.strategy import quotes

MAX_ORDER = 100  # shares offered on each side
MAX_STOCK = 500  # shares held or owed at most

# There is no order book, so we cannot know if a client would have come to us.
# Three answers, from the kindest to the harshest.
SERVED = {
    "generous": {"must_beat": False, "share": 1.0},
    "shared": {"must_beat": False, "share": 0.25},
    "strict": {"must_beat": True, "share": 1.0},
}


def replay(trades, strategy, tick, must_beat, share):
    """Replay the trades of one market, in time order.

    must_beat  True: the client comes only if our price is strictly better
               than the price it really paid. False: an equal price is enough.
    share      part of the client's order that comes to us

    Returns our gain in dollars after each trade, and the shares traded.
    """
    cash, stock, traded = 0.0, 0.0, 0.0
    gains = []
    columns = ["price", "direction", "shares", "mid_before", "volatility", "mid"]
    for price, direction, size, mid_before, volatility, mid in trades[columns].to_numpy():
        # We choose our prices with what we knew before the trade.
        buy, sell = quotes(100 * mid_before, stock, volatility, tick, **strategy)
        ours = sell if direction > 0 else buy

        # How much better is our price for the client, in cents?
        advantage = direction * (100 * price - ours)
        comes = advantage > 1e-6 if must_beat else advantage > -1e-6

        if comes and 0 < ours < 100:
            room = MAX_STOCK + direction * stock
            amount = min(size * share, MAX_ORDER, room)
            stock -= direction * amount
            cash += direction * amount * ours / 100
            traded += amount
        gains.append(cash + stock * mid)
    return np.array(gains), traded