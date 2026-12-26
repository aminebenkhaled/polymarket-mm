import pandas as pd
import pytest

from pmm.signs import add_signs, past_echo, past_sum


def make_trades(ts, **columns):
    return pd.DataFrame({"market": 0, "ts": ts, **columns})


def test_past_sum_ignores_the_present_and_the_old():
    trades = make_trades([0, 50, 100, 100, 200])
    values = pd.Series([1, 10, 100, 1000, 10000])

    # At 100, the two trades of the same second are ignored. At 200, only
    # the last 100 seconds count.
    assert past_sum(values, trades, 100).tolist() == [0, 1, 11, 11, 1100]


def test_past_sum_does_not_mix_markets():
    trades = pd.DataFrame({"market": [0, 1, 0], "ts": [0, 10, 20]})

    assert past_sum(pd.Series([1, 10, 100]), trades, 60).tolist() == [0, 0, 1]


def test_signs_on_a_small_example():
    trades = make_trades(
        [0, 10, 20, 30],
        mid=[0.50, 0.53, 0.49, 0.49],
        direction=[1, 1, -1, 1],
        shares=[100, 200, 100, 50],
    )

    signs = add_signs(trades).iloc[3]

    assert signs["volatility"] == pytest.approx(5)  # moves of 3 and -4 cents
    assert signs["imbalance"] == pytest.approx(0.5)  # (100 + 200 - 100) / 400
    assert signs["pace"] == 3


def test_changing_the_future_does_not_change_the_signs():
    trades = make_trades([0, 10, 20], mid=[0.50, 0.53, 0.49], direction=[1, 1, -1], shares=[100, 200, 100])
    changed = trades.copy()
    changed.loc[2, ["mid", "direction", "shares"]] = [0.90, 1, 9999]

    names = ["volatility", "imbalance", "pace", "burst"]
    pd.testing.assert_frame_equal(add_signs(trades)[names], add_signs(changed)[names])


def test_echo_fades_with_time():
    trades = make_trades([0, 0, 30, 60])

    # Two trades at 0, seen 30 seconds later, then 60 seconds later.
    fade = 0.3679
    assert past_echo(trades, 30).tolist() == pytest.approx([0, 0, 2 * fade, (2 * fade + 1) * fade], abs=1e-3)