"""Bursts: does one trade bring the next ones?

A Hawkes process splits the trades in two kinds:
- those that come on their own, at a background pace;
- those triggered by an earlier trade, soon after it.
"""

import numpy as np


def fit_hawkes(times, block=7200, steps=300):
    """Fit the model with the EM algorithm. Times are in seconds, in order.

    The background pace can change from one block of time to the next, so
    that a busy evening is not mistaken for a chain reaction.

    Returns:
    triggered  average number of trades directly triggered by one trade
    memory     how long the effect of a trade lasts, in seconds
    """
    times = np.unique(times).astype(float)
    gaps = np.diff(times, prepend=times[0])
    blocks = ((times - times[0]) // block).astype(int)
    length = np.full(blocks[-1] + 1, float(block))
    length[-1] = max(times[-1] - times[0] - block * blocks[-1], 1)

    triggered, memory = 0.5, 60.0
    background = np.bincount(blocks, minlength=len(length)) / length / 2
    for _ in range(steps):
        # Echo of the past trades at each trade, and its average age.
        fade = np.exp(-gaps / memory)
        echo, age = np.zeros(len(times)), np.zeros(len(times))
        for i in range(1, len(times)):
            echo[i] = fade[i] * (echo[i - 1] + 1)
            age[i] = fade[i] * (age[i - 1] + gaps[i] * (echo[i - 1] + 1))

        # Step 1: how likely is it that each trade was triggered?
        from_past = triggered / memory * echo
        pace = background[blocks] + from_past
        chance = from_past / pace

        # Step 2: update the model with these chances.
        old = triggered
        background = np.bincount(blocks, weights=1 - chance, minlength=len(length)) / length
        memory = (triggered / memory * age / pace).sum() / chance.sum()
        triggered = chance.mean()
        if abs(triggered - old) < 1e-6:
            break
    return triggered, memory