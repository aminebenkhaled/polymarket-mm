"""Choose the buying and the selling price of our market maker.

A simplified version of Avellaneda and Stoikov (2008): lean against the
stock, and widen the gap when the risk is high. All prices are in cents.
"""

import math

FIXED = {"base": 0.5, "widen": 0.0, "lean": 0.0}
WIDEN = {"base": 0.5, "widen": 0.5, "lean": 0.0}
WIDEN_AND_LEAN = {"base": 0.5, "widen": 0.5, "lean": 0.1}


def quotes(mid, stock, volatility, tick, base, widen, lean):
    """Return our buying price and our selling price.

    base   half of the gap when nothing moves
    widen  cents added on each side for each cent of volatility
    lean   cents the prices go down for each 100 shares we hold
    tick   smallest price step allowed by the market
    """
    center = mid - lean * stock / 100
    half = base + widen * volatility

    # Round away from the center, so the gap is never smaller than planned.
    # The tiny number protects against rounding errors like 50.00000001.
    buy = tick * math.floor((center - half) / tick + 1e-6)
    sell = tick * math.ceil((center + half) / tick - 1e-6)
    return buy, sell