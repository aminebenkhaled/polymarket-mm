"""How sure are we of an average?"""

import numpy as np


def margin(values, events, draws=2000, seed=0):
    """95% interval of the average, redrawing whole events at random.

    Trades on the same event move together, so they are not independent
    pieces of evidence. Redrawing events keeps them together.
    """
    totals = values.groupby(events).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(totals), size=(draws, len(totals)))
    redrawn = totals[picks].sum(axis=1)
    averages = redrawn[:, 0] / redrawn[:, 1]
    return np.percentile(averages, [2.5, 97.5])