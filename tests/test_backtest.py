import pandas as pd
import pytest

from pmm.backtest import MAX_STOCK, SERVED, replay
from pmm.strategy import FIXED

COLUMNS = ["price", "direction", "shares", "mid_before", "volatility", "mid"]


def play(rows, served):
    trades = pd.DataFrame(rows, columns=COLUMNS)
    return replay(trades, FIXED, tick=1, **SERVED[served])


def test_buying_and_selling_back_earns_the_gap():
    # The middle stays at 50, so we post 49 and 51.
    rows = [(0.51, 1, 100, 0.50, 0, 0.50), (0.49, -1, 100, 0.50, 0, 0.50)]

    gains, traded = play(rows, "generous")

    assert gains.tolist() == pytest.approx([1, 2])
    assert traded == 200


def test_we_lose_when_the_price_jumps_after_our_sale():
    gains, _ = play([(0.51, 1, 100, 0.50, 0, 0.60)], "generous")

    assert gains[-1] == pytest.approx(-9)


def test_harsher_rules_bring_fewer_clients():
    rows = [(0.51, 1, 100, 0.50, 0, 0.50)]

    assert play(rows, "shared")[1] == 25
    assert play(rows, "strict")[1] == 0  # our price is equal, not better


def test_stock_never_goes_over_the_limit():
    rows = [(0.49, -1, 1000, 0.50, 0, 0.50)] * 20

    _, traded = play(rows, "generous")

    assert traded == MAX_STOCK