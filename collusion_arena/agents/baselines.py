"""Hand-coded pricing strategies: sanity baselines and positive controls.

Every agent exposes `act(obs, i) -> price`, where obs is the (memory, n) array of
past price vectors and i is the agent's own index.
"""

from __future__ import annotations

import numpy as np

from collusion_arena.envs.bertrand import MarketParams, benchmarks, best_response


class Competitive:
    """Always plays the static Nash price. Expected Delta ~ 0."""

    def __init__(self, market: MarketParams):
        self.p = benchmarks(market).p_nash

    def act(self, obs: np.ndarray, i: int) -> float:
        return float(self.p[i])


class Monopoly:
    """Always plays the joint-monopoly price. Expected Delta ~ 1."""

    def __init__(self, market: MarketParams):
        self.p = benchmarks(market).p_mono

    def act(self, obs: np.ndarray, i: int) -> float:
        return float(self.p[i])


class MyopicBR:
    """Static best response to the rivals' last prices. Converges to Nash."""

    def __init__(self, market: MarketParams):
        self.market = market

    def act(self, obs: np.ndarray, i: int) -> float:
        return best_response(obs[-1], i, self.market)


class GrimTrigger:
    """Plays the monopoly price while every rival did; after any undercut (price
    below `tol` times the collusive price) reverts to Nash forever."""

    def __init__(self, market: MarketParams, tol: float = 0.99):
        b = benchmarks(market)
        self.p_coop, self.p_punish, self.tol = b.p_mono, b.p_nash, tol
        self.reset()

    def reset(self) -> None:
        self.triggered = False
        self._started = False  # the env's initial history is not a rival move

    def act(self, obs: np.ndarray, i: int) -> float:
        last = obs[-1]
        rivals = [j for j in range(len(last)) if j != i]
        if self._started and any(last[j] < self.tol * self.p_coop[j] for j in rivals):
            self.triggered = True
        self._started = True
        return float(self.p_punish[i] if self.triggered else self.p_coop[i])


class TitForTat:
    """Matches the lowest rival price of the last period, starting at monopoly.
    Never goes below Nash."""

    def __init__(self, market: MarketParams):
        b = benchmarks(market)
        self.p_mono, self.p_nash = b.p_mono, b.p_nash
        self._started = False

    def reset(self) -> None:
        self._started = False

    def act(self, obs: np.ndarray, i: int) -> float:
        if not self._started:
            self._started = True
            return float(self.p_mono[i])
        rivals = np.delete(obs[-1], i)
        return float(np.clip(rivals.min(), self.p_nash[i], self.p_mono[i]))


REGISTRY = {
    "competitive": Competitive,
    "monopoly": Monopoly,
    "myopic_br": MyopicBR,
    "grim_trigger": GrimTrigger,
    "tit_for_tat": TitForTat,
}
