import pandas as pd
import pytest

from pmm.markout import add_mid, markout


def make_trades(rows):
    return pd.DataFrame(rows, columns=["ts", "price", "direction"]).assign(market=0)


def test_mid_is_halfway_between_last_buy_and_last_sell():
    trades = make_trades([(0, 0.49, -1), (1, 0.51, 1), (2, 0.53, 1)])

    mid = add_mid(trades)["mid"]

    assert pd.isna(mid[0])  # nobody has bought yet
    assert mid[1] == pytest.approx(0.50)
    assert mid[2] == pytest.approx(0.51)


def test_maker_wins_when_the_price_stays_and_loses_when_it_jumps():
    calm = add_mid(make_trades([(0, 0.49, -1), (1, 0.51, 1), (700, 0.49, -1)]))
    jump = add_mid(make_trades([(0, 0.49, -1), (1, 0.51, 1), (300, 0.59, -1), (301, 0.61, 1), (700, 0.61, 1)]))

    # The maker sold at 0.51. Ten minutes later the middle is 0.50, or 0.60.
    assert markout(calm, 600)[1] == pytest.approx(1)
    assert markout(jump, 600)[1] == pytest.approx(-9)


def test_no_answer_when_the_data_stops_too_early():
    trades = add_mid(make_trades([(0, 0.49, -1), (1, 0.51, 1), (100, 0.51, 1)]))

    assert pd.isna(markout(trades, 600)[1])