from cost_util import cost_per_verified_success, token_cost_usd


def test_token_cost_uses_the_model_prices():
    cost = token_cost_usd(1_000_000, 1_000_000, 0.20, 1.50)
    assert cost == 1.70


def test_cpvs_is_missing_when_nothing_verified():
    assert cost_per_verified_success(1.25, 0) is None
    assert cost_per_verified_success(1.25, 2) == 0.625
