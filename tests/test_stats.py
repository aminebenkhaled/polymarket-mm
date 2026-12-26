import numpy as np
import pandas as pd
import pytest

from pmm.stats import margin


def test_margin_is_zero_when_all_values_are_equal():
    values = pd.Series([0.5] * 10)
    events = pd.Series([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])

    assert margin(values, events) == pytest.approx([0.5, 0.5])


def test_repeating_the_same_event_does_not_make_us_more_sure():
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    events = pd.Series([0, 1, 2, 3])
    many_values = pd.Series(np.repeat(values.to_numpy(), 100))
    many_events = pd.Series(np.repeat(events.to_numpy(), 100))

    assert margin(many_values, many_events) == pytest.approx(margin(values, events))