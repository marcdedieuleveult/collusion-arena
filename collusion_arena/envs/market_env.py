"""Multi-agent repeated pricing environment with a PettingZoo-style ParallelEnv API.

We follow the PettingZoo `ParallelEnv` conventions (reset -> (obs, infos);
step(actions) -> (obs, rewards, terminations, truncations, infos), dicts keyed by
agent name) without depending on the pettingzoo package yet. Wrapping it as a
true `pettingzoo.ParallelEnv` is a one-file change once deep RL agents need it.

Observation of each firm: the last `memory` price vectors, shape (memory, n),
plus the last profits in `infos`.
"""

from __future__ import annotations

import numpy as np

from collusion_arena.envs.bertrand import MarketParams, profit


class RepeatedBertrandEnv:
    metadata = {"name": "repeated_bertrand_v0"}

    def __init__(
        self, market: MarketParams | None = None, horizon: int = 1000, memory: int = 1, init_price: float | None = None
    ):
        self.market = market or MarketParams()
        self.horizon = horizon
        self.memory = memory
        self.possible_agents = [f"firm_{i}" for i in range(self.market.n)]
        self.agents: list[str] = []
        self.init_price = init_price
        self.t = 0
        self._history: np.ndarray | None = None

    def _obs(self) -> dict[str, np.ndarray]:
        return {a: self._history.copy() for a in self.agents}

    def reset(self, seed: int | None = None, options: dict | None = None):
        self.agents = list(self.possible_agents)
        self.t = 0
        p0 = self.init_price if self.init_price is not None else float(np.mean(self.market.c_arr) + self.market.mu)
        self._history = np.full((self.memory, self.market.n), p0)
        return self._obs(), {a: {} for a in self.agents}

    def step(self, actions: dict[str, float]):
        p = np.array([float(actions[a]) for a in self.possible_agents])
        pi = profit(p, self.market)
        self._history = np.vstack([self._history[1:], p])
        self.t += 1
        trunc = self.t >= self.horizon
        rewards = {a: float(pi[i]) for i, a in enumerate(self.possible_agents)}
        terms = {a: False for a in self.agents}
        truncs = {a: trunc for a in self.agents}
        infos = {a: {"prices": p.copy(), "profits": pi.copy()} for a in self.agents}
        obs = self._obs()
        if trunc:
            self.agents = []
        return obs, rewards, terms, truncs, infos


def simulate(env: RepeatedBertrandEnv, agents: list, seed: int = 0):
    """Play `agents` (one per firm, each with .act(obs, i)) for env.horizon periods.

    Returns prices and profits, each of shape (horizon, n).
    """
    obs, _ = env.reset(seed=seed)
    for ag in agents:
        if hasattr(ag, "reset"):
            ag.reset()
    prices, profits = [], []
    names = env.possible_agents
    while env.agents:
        actions = {name: agents[i].act(obs[name], i) for i, name in enumerate(names)}
        obs, _, _, _, infos = env.step(actions)
        prices.append(infos[names[0]]["prices"])
        profits.append(infos[names[0]]["profits"])
    return np.array(prices), np.array(profits)
