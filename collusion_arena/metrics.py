"""Metrics: profit gain Delta, limit-cycle statistics and impulse responses."""

from __future__ import annotations

import numpy as np

from collusion_arena.agents.qlearning import greedy_path, limit_cycle
from collusion_arena.envs.bertrand import Benchmarks, PriceGrid


def profit_gain(profits: np.ndarray, bench: Benchmarks) -> float:
    """Average profit gain over periods and firms. profits: (T, n)."""
    return float(np.mean(bench.delta(profits.mean(axis=0))))


def session_outcome(Q: np.ndarray, s0: int, grid: PriceGrid, bench: Benchmarks) -> dict:
    """Outcome of one converged session: greedy play from its last state reaches a
    limit cycle; report its length, average prices and Delta (Calvano's measure)."""
    m = grid.m
    cyc = limit_cycle(Q, s0, m)
    a = np.stack([cyc // m, cyc % m], axis=1)
    prices = grid.prices[a]  # (L, 2)
    profits = grid.profit_table()[a[:, 0], a[:, 1]]  # (L, 2)
    return {
        "cycle_len": int(len(cyc)),
        "avg_price": prices.mean(axis=0).tolist(),
        "delta": float(np.mean(bench.delta(profits.mean(axis=0)))),
        "cycle_start_state": int(cyc[0]),
    }


def impulse_response(
    Q: np.ndarray, s0: int, grid: PriceGrid, horizon: int = 20, pre: int = 3, deviator: int = 0
) -> np.ndarray:
    """Calvano-style impulse response for one session.

    Start on the session's limit cycle, let firm `deviator` deviate for one period
    to the static best response (on the grid) to the rival's current price, then let
    both firms play their greedy strategies again. Returns prices, shape (pre + 1 + horizon, 2);
    the deviation happens at index `pre`.
    """
    m = grid.m
    p = grid.prices
    s = int(limit_cycle(Q, s0, m)[0])
    path = greedy_path(Q, s, pre, m)
    s_dev = int(path[-1, 0] * m + path[-1, 1]) if pre > 0 else s
    rival_action = Q[1 - deviator, s_dev].argmax()
    # best response on the grid to the rival's price this period
    profits = grid.profit_table()
    if deviator == 0:
        a_dev = int(profits[:, rival_action, 0].argmax())
    else:
        a_dev = int(profits[rival_action, :, 1].argmax())
    after = greedy_path(Q, s_dev, horizon + 1, m, force={0: (deviator, a_dev)})
    return p[np.vstack([path, after])]
