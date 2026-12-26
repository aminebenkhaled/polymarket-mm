import pytest

from pmm.strategy import FIXED, WIDEN, WIDEN_AND_LEAN, quotes


@pytest.mark.parametrize(
    "strategy, stock, volatility, buy, sell",
    [
        (FIXED, 0, 0, 49, 51),
        (FIXED, 500, 4, 49, 51),  # never changes
        (WIDEN, 0, 4, 47, 53),  # agitated: 2 cents more on each side
        (WIDEN_AND_LEAN, 500, 0, 49, 50),  # too many shares: sell cheaper
        (WIDEN_AND_LEAN, -500, 0, 50, 51),  # shares to buy back: pay more
        (WIDEN_AND_LEAN, 500, 4, 47, 52),  # both at once
    ],
)
def test_prices_around_50_cents(strategy, stock, volatility, buy, sell):
    assert quotes(50, stock, volatility, tick=1, **strategy) == pytest.approx((buy, sell))


def test_small_ticks_allow_finer_prices():
    assert quotes(50, 0, 0, tick=0.1, **FIXED) == pytest.approx((49.5, 50.5))