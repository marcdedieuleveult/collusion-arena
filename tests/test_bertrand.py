import numpy as np
import pytest

from collusion_arena.envs.bertrand import (
    MarketParams,
    PriceGrid,
    benchmarks,
    best_response,
    demand,
    nash_price,
    profit,
)

M = MarketParams()


def test_shares_are_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.5, 3.0, size=(1000, 2))
    q = demand(p, M)
    assert np.all(q > 0)
    assert np.all(q.sum(axis=-1) < 1)  # the outside good keeps a positive share


def test_demand_is_stable_for_extreme_prices():
    q = demand(np.array([[-50.0, 80.0], [500.0, 500.0]]), M)
    assert np.all(np.isfinite(q))


def test_nash_is_a_best_response_fixed_point():
    pn = nash_price(M)
    for i in range(M.n):
        assert best_response(pn, i, M) == pytest.approx(pn[i], abs=1e-9)


def test_nash_first_order_condition():
    pn = nash_price(M)
    h = 1e-6
    for i in range(M.n):
        up, dn = pn.copy(), pn.copy()
        up[i] += h
        dn[i] -= h
        deriv = (profit(up, M)[i] - profit(dn, M)[i]) / (2 * h)
        assert abs(deriv) < 1e-6


def test_calvano_benchmark_values():
    # Values reported for the Calvano et al. (2020) baseline: pN = 1.4729, pM = 1.9250
    b = benchmarks(M)
    assert b.p_nash == pytest.approx([1.4729, 1.4729], abs=1e-4)
    assert b.p_mono == pytest.approx([1.9250, 1.9250], abs=1e-4)
    assert np.all(b.pi_mono > b.pi_nash)


def test_monopoly_maximizes_joint_profit():
    b = benchmarks(M)
    best = profit(b.p_mono, M).sum()
    for dp in (-0.01, 0.01):
        assert profit(b.p_mono + dp, M).sum() < best


def test_delta_endpoints():
    b = benchmarks(M)
    assert b.delta(b.pi_nash) == pytest.approx([0, 0])
    assert b.delta(b.pi_mono) == pytest.approx([1, 1])


def test_price_grid_matches_calvano():
    g = PriceGrid(M, m=15, xi=0.1)
    p = g.prices
    b = benchmarks(M)
    assert len(p) == 15
    assert p[0] == pytest.approx(b.p_nash[0] - 0.1 * (b.p_mono[0] - b.p_nash[0]))
    assert p[-1] == pytest.approx(b.p_mono[0] + 0.1 * (b.p_mono[0] - b.p_nash[0]))
    t = g.profit_table()
    assert t.shape == (15, 15, 2)
    assert t[3, 7, 0] == pytest.approx(t[7, 3, 1])  # symmetry


def test_asymmetric_market_runs():
    m = MarketParams(n=3, a=(2.0, 2.1, 1.9), c=(1.0, 1.0, 1.1))
    b = benchmarks(m)
    assert b.p_nash.shape == (3,)
    assert np.all(b.p_nash > m.c_arr)
