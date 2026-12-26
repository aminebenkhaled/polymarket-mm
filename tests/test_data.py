import pandas as pd
import pytest

from pmm.data import drop_copies

TRADE = {"ts": 1, "price": 0.67, "size": 10, "tx_hash": "a", "wallet": "paul"}


@pytest.mark.parametrize("n_copies", [1, 2, 14, 100])
def test_copies_are_kept_once(n_copies):
    fills = pd.DataFrame([TRADE] * n_copies)

    assert len(drop_copies(fills)) == 1


@pytest.mark.parametrize("column, value", [("tx_hash", "b"), ("wallet", "julie"), ("size", 11)])
def test_rows_with_one_difference_are_both_kept(column, value):
    fills = pd.DataFrame([TRADE, {**TRADE, column: value}])

    assert len(drop_copies(fills)) == 2