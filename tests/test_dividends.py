from math import exp

import pytest

from optiontools import options


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("contract", [
    options.European, options.AssetOrNothing, options.CashOrNothing,
])
def test_continuous_yield_matches_prepaid_forward(contract, kind):
    # A dividend-paying spot is equivalent to a prepaid forward with no yield.
    spot, strike, rate, vol, years, yield_rate = 100, 105, .05, .2, 2, .06
    kwargs = {"C": 10} if contract is options.CashOrNothing else {}
    args = (strike, rate, vol, years, kind)
    actual = contract(spot, *args, q=yield_rate, **kwargs)
    reference = contract(spot * exp(-yield_rate * years), *args, **kwargs)
    assert actual.price() == pytest.approx(reference.price(), abs=1e-10)
