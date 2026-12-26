import pandas as pd
import pytest
from pmm.data import convert_to_yes, drop_copies, keep_balanced, simplify

TRADE = {"ts": 1, "price": 0.67, "size": 10, "tx_hash": "a", "wallet": "paul"}


@pytest.mark.parametrize("n_copies", [1, 2, 14, 100])
def test_copies_are_kept_once(n_copies):
    fills = pd.DataFrame([TRADE] * n_copies)

    assert len(drop_copies(fills)) == 1


@pytest.mark.parametrize("column, value", [("tx_hash", "b"), ("wallet", "julie"), ("size", 11)])
def test_rows_with_one_difference_are_both_kept(column, value):
    fills = pd.DataFrame([TRADE, {**TRADE, column: value}])

    assert len(drop_copies(fills)) == 2




TOKENS = {"yes_token": True, "no_token": False}


@pytest.mark.parametrize(
    "side, asset_id, price, yes_price, yes_size",
    [
        ("BUY", "yes_token", 0.51, 0.51, 100),
        ("SELL", "yes_token", 0.49, 0.49, -100),
        ("BUY", "no_token", 0.51, 0.49, -100),
        ("SELL", "no_token", 0.49, 0.51, 100),
    ],
)
def test_the_four_possible_trades(side, asset_id, price, yes_price, yes_size):
    fills = pd.DataFrame([{"side": side, "asset_id": asset_id, "price": price, "size": 100}])

    result = convert_to_yes(fills, TOKENS).iloc[0]

    assert result["yes_price"] == pytest.approx(yes_price)
    assert result["yes_size"] == yes_size


def test_unknown_share_raises_an_error():
    fills = pd.DataFrame([{"side": "BUY", "asset_id": "mystery", "price": 0.5, "size": 1}])

    with pytest.raises(ValueError):
        convert_to_yes(fills, TOKENS)   


def test_unbalanced_trades_are_dropped():
    fills = pd.DataFrame({
        "tx_hash": ["a", "a", "b"],
        "condition_id": ["m", "m", "m"],
        "yes_size": [100, -100, 50],  # trade b has nobody on the other side
    })

    assert keep_balanced(fills)["tx_hash"].tolist() == ["a", "a"]


def test_simplify_sorts_by_time_and_hides_wallets():
    fills = pd.DataFrame({
        "ts": [20, 20, 10, 10],
        "tx_hash": ["b", "b", "a", "a"],
        "condition_id": ["m"] * 4,
        "wallet": ["0xpaul", "0xjulie", "0xpaul", "0xmarie"],
        "yes_price": [0.6, 0.6, 0.5, 0.5],
        "yes_size": [1, -1, 2, -2],
        "price": [0.6, 0.4, 0.5, 0.5],
        "size": [1, 1, 2, 2],
    })

    result = simplify(fills, pd.DataFrame({"condition_id": ["other", "m"]}))

    assert result["ts"].tolist() == [10, 10, 20, 20]
    assert result["trade"].tolist() == [0, 0, 1, 1]
    assert result["market"].tolist() == [1, 1, 1, 1]
    assert result["wallet"].nunique() == 3
    assert "0x" not in result.to_string()