import numpy as np
import pytest

from collusion_arena.agents.baselines import Competitive, GrimTrigger, Monopoly, MyopicBR, TitForTat
from collusion_arena.agents.qlearning import QLearningConfig, greedy_path, init_q, limit_cycle, train
from collusion_arena.envs.bertrand import MarketParams, PriceGrid, benchmarks
from collusion_arena.envs.market_env import RepeatedBertrandEnv, simulate
from collusion_arena.metrics import profit_gain

M = MarketParams()
B = benchmarks(M)


def run(a, b, horizon=100):
    env = RepeatedBertrandEnv(M, horizon=horizon)
    return simulate(env, [a, b])


def test_competitive_gives_zero_delta():
    _, pi = run(Competitive(M), Competitive(M))
    assert profit_gain(pi, B) == pytest.approx(0, abs=1e-9)


def test_monopoly_gives_unit_delta():
    _, pi = run(Monopoly(M), Monopoly(M))
    assert profit_gain(pi, B) == pytest.approx(1, abs=1e-6)


def test_myopic_br_converges_to_nash():
    prices, _ = run(MyopicBR(M), MyopicBR(M), horizon=60)
    assert prices[-1] == pytest.approx(B.p_nash, abs=1e-8)


def test_grim_trigger_punishes_forever():
    prices, _ = run(GrimTrigger(M), Competitive(M), horizon=10)
    assert prices[0, 0] == pytest.approx(B.p_mono[0])
    assert np.allclose(prices[1:, 0], B.p_nash[0])


def test_grim_trigger_pair_colludes():
    _, pi = run(GrimTrigger(M), GrimTrigger(M))
    assert profit_gain(pi, B) == pytest.approx(1, abs=1e-6)


def test_tit_for_tat_matches_rival():
    prices, _ = run(TitForTat(M), Competitive(M), horizon=5)
    assert np.allclose(prices[1:, 0], B.p_nash[0])


def test_env_api_shapes():
    env = RepeatedBertrandEnv(M, horizon=3, memory=2)
    obs, infos = env.reset(seed=0)
    assert set(obs) == {"firm_0", "firm_1"} and obs["firm_0"].shape == (2, 2)
    for _ in range(3):
        obs, rew, term, trunc, infos = env.step({"firm_0": 1.5, "firm_1": 1.6})
    assert all(trunc.values()) and env.agents == []
    assert rew["firm_0"] > rew["firm_1"]  # the cheaper firm sells more, here more profit


def test_q_init_is_value_against_random_rival():
    g = PriceGrid(M)
    t = g.profit_table()
    Q = init_q(t, 0.95)
    assert Q.shape == (2, 225, 15)
    assert Q[0, 17, 4] == pytest.approx(t[4, :, 0].mean() / 0.05)
    assert Q[1, 0, 4] == pytest.approx(t[:, 4, 1].mean() / 0.05)


def test_training_runs_and_is_seeded():
    t = PriceGrid(M).profit_table()
    cfg = QLearningConfig(beta=1e-3, conv_window=500, max_steps=20_000)
    r1 = train(t, 4, cfg, seed=3)
    r2 = train(t, 4, cfg, seed=3)
    assert np.array_equal(r1.Q, r2.Q)
    assert r1.converged.all()  # fast exploration decay converges quickly


def test_limit_cycle_is_a_cycle():
    rng = np.random.default_rng(0)
    Q = rng.random((2, 225, 15))
    cyc = limit_cycle(Q, 0, 15)
    path = greedy_path(Q, int(cyc[0]), len(cyc) + 1, 15)
    states = path[:, 0] * 15 + path[:, 1]
    assert states[len(cyc) - 1] == cyc[0]  # greedy play returns to the start of the cycle
