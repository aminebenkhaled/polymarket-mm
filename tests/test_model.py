import numpy as np
import pandas as pd
import pytest

from pmm.model import HORIZON, caught, split_by_day


def test_training_stops_before_the_test_day():
    midnight = pd.Timestamp("2026-01-22").timestamp()
    ts = midnight + np.array([-5000, -HORIZON - 1, -300, 0, 86399, 86400])

    train, test = split_by_day(pd.DataFrame({"ts": ts}), "2026-01-22")

    assert train.index.tolist() == [0, 1]  # 5 minutes before midnight is too late
    assert test.index.tolist() == [3, 4]


def test_caught_counts_the_bad_trades_in_the_riskiest_part():
    risk = np.arange(100)
    bad = np.zeros(100)
    bad[[99, 95, 20, 10]] = 1  # two in the riskiest ten, two elsewhere

    assert caught(bad, risk) == pytest.approx(0.5)