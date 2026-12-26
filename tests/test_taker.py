import pandas as pd

from pmm.data import group_trades
from pmm.taker import client_direction, known_direction, tick_rule


def test_client_is_the_one_equal_to_the_sum_of_the_others():
    # Real trade: 567 + 64 = 631.
    fills = pd.DataFrame({"trade": [0, 0, 0], "yes_size": [631, -567, -64]})

    assert known_direction(fills).to_dict() == {0: 1}


def test_two_wallets_are_not_enough_to_know():
    fills = pd.DataFrame({"trade": [0, 0], "yes_size": [100, -100]})

    assert known_direction(fills).empty


def test_tick_rule_follows_the_last_price_change():
    trades = pd.DataFrame({"market": 0, "price": [0.60, 0.62, 0.62, 0.59]})

    assert tick_rule(trades).tolist() == [0, 1, 1, -1]


def test_tick_rule_does_not_mix_markets():
    trades = pd.DataFrame({"market": [0, 1, 0, 1], "price": [0.50, 0.90, 0.51, 0.89]})

    assert tick_rule(trades).tolist() == [0, 0, 1, -1]


def test_group_trades_gives_one_row_per_trade():
    fills = pd.DataFrame({
        "trade": [0, 0, 0],
        "ts": 10,
        "market": 3,
        "wallet": [1, 2, 3],
        "yes_price": [0.53, 0.50, 0.54],
        "yes_size": [400, -100, -300],
    })

    trade = group_trades(fills).loc[0]

    assert trade["shares"] == 400
    assert trade["wallets"] == 3
    assert round(trade["price"], 4) == 0.53


def test_certain_direction_wins_over_the_tick_rule():
    # Trade 1: the price goes up, so the tick rule says +1.
    # But the client is certain, and it sells: 300 = 200 + 100.
    fills = pd.DataFrame({
        "trade": [0, 0, 1, 1, 1],
        "yes_size": [10, -10, -300, 200, 100],
    })
    trades = pd.DataFrame({"market": 0, "price": [0.50, 0.52]})

    assert tick_rule(trades).tolist() == [0, 1]
    assert client_direction(fills, trades).tolist() == [0, -1]