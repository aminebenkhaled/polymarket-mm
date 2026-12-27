import numpy as np
import pytest

from pmm.hawkes import fit_hawkes


def simulate(triggered, memory, pace, duration, seed=0):
    """Fake trades: some come alone, and each one can trigger others."""
    rng = np.random.default_rng(seed)
    new = rng.uniform(0, duration, rng.poisson(pace * duration))
    everything = [new]
    while len(new) > 0:
        children = rng.poisson(triggered, len(new))
        new = np.repeat(new, children) + rng.exponential(memory, children.sum())
        everything.append(new)
    times = np.sort(np.concatenate(everything))
    return times[times < duration]


def test_finds_the_right_answer_on_fake_bursts():
    times = simulate(triggered=0.6, memory=30, pace=0.02, duration=150_000)

    triggered, memory = fit_hawkes(times)

    assert triggered == pytest.approx(0.6, abs=0.06)
    assert memory == pytest.approx(30, abs=5)


def test_finds_no_burst_when_there_is_none():
    times = simulate(triggered=0, memory=30, pace=0.02, duration=150_000)

    triggered, _ = fit_hawkes(times)

    assert triggered < 0.05