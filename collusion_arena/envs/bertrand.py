"""Repeated differentiated-product Bertrand game with logit demand (Calvano et al., 2020).

Demand of firm i given the price vector p (n firms plus an outside good):

    q_i(p) = exp((a_i - p_i) / mu) / (sum_j exp((a_j - p_j) / mu) + exp(a_0 / mu))

Profit: pi_i(p) = (p_i - c_i) q_i(p).

Every function here accepts a price array of shape (..., n) so that it can be
used on a single price vector, a grid of price profiles, or a batch of sessions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize


@dataclass(frozen=True)
class MarketParams:
    """Parameters of the logit Bertrand market. Defaults follow Calvano et al. (2020)."""

    n: int = 2
    a: tuple[float, ...] = (2.0, 2.0)
    c: tuple[float, ...] = (1.0, 1.0)
    a0: float = 0.0
    mu: float = 0.25

    def __post_init__(self) -> None:
        if len(self.a) != self.n or len(self.c) != self.n:
            raise ValueError("a and c must have length n")
        if self.mu <= 0:
            raise ValueError("mu must be positive")

    @property
    def a_arr(self) -> np.ndarray:
        return np.asarray(self.a, dtype=float)

    @property
    def c_arr(self) -> np.ndarray:
        return np.asarray(self.c, dtype=float)

    @classmethod
    def symmetric(cls, n: int = 2, a: float = 2.0, c: float = 1.0, a0: float = 0.0, mu: float = 0.25):
        return cls(n=n, a=(a,) * n, c=(c,) * n, a0=a0, mu=mu)


def demand(p: np.ndarray, m: MarketParams) -> np.ndarray:
    """Market shares q_i, shape (..., n). Computed with a log-sum-exp shift for stability."""
    p = np.asarray(p, dtype=float)
    u = (m.a_arr - p) / m.mu  # (..., n)
    u0 = np.full(p.shape[:-1] + (1,), m.a0 / m.mu)
    shift = np.maximum(u.max(axis=-1, keepdims=True), u0)
    e = np.exp(u - shift)
    e0 = np.exp(u0 - shift)
    return e / (e.sum(axis=-1, keepdims=True) + e0)


def profit(p: np.ndarray, m: MarketParams) -> np.ndarray:
    """Per-firm profits pi_i = (p_i - c_i) q_i, shape (..., n)."""
    p = np.asarray(p, dtype=float)
    return (p - m.c_arr) * demand(p, m)


def best_response(p: np.ndarray, i: int, m: MarketParams) -> float:
    """Static best response of firm i to the rivals' prices in p.

    The first-order condition of max_{p_i} (p_i - c_i) q_i is
        1 - (p_i - c_i)(1 - q_i) / mu = 0,
    and the left-hand side is strictly decreasing in p_i, so the root is unique.
    """
    p = np.array(p, dtype=float)

    def foc(x: float) -> float:
        p[i] = x
        q = demand(p, m)[i]
        return 1.0 - (x - m.c_arr[i]) * (1.0 - q) / m.mu

    lo, hi = m.c_arr[i], m.c_arr[i] + 1.0
    while foc(hi) > 0:  # widen until the FOC changes sign
        hi += 1.0
    return brentq(foc, lo, hi, xtol=1e-14)


def nash_price(m: MarketParams, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """Static Nash equilibrium: fixed point of simultaneous best responses."""
    p = m.c_arr + m.mu  # any start above cost works
    for _ in range(max_iter):
        new = np.array([best_response(p, i, m) for i in range(m.n)])
        if np.max(np.abs(new - p)) < tol:
            return new
        p = new
    raise RuntimeError("best-response iteration did not converge")


def monopoly_price(m: MarketParams) -> np.ndarray:
    """Joint-profit-maximizing price vector (the firms act as one monopolist)."""
    res = minimize(
        lambda x: -profit(x, m).sum(),
        x0=nash_price(m) + 0.3,
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20_000},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


@dataclass(frozen=True)
class Benchmarks:
    p_nash: np.ndarray
    p_mono: np.ndarray
    pi_nash: np.ndarray
    pi_mono: np.ndarray

    def delta(self, avg_profit: np.ndarray | float) -> np.ndarray:
        """Profit gain Delta = (pi - pi^N) / (pi^M - pi^N), firm-wise (0 = Nash, 1 = monopoly)."""
        return (np.asarray(avg_profit) - self.pi_nash) / (self.pi_mono - self.pi_nash)


def benchmarks(m: MarketParams) -> Benchmarks:
    pn, pm = nash_price(m), monopoly_price(m)
    return Benchmarks(pn, pm, profit(pn, m), profit(pm, m))


@dataclass(frozen=True)
class PriceGrid:
    """Discrete price set used by tabular agents: m points evenly spaced on
    [p^N - xi (p^M - p^N), p^M + xi (p^M - p^N)] (Calvano et al., 2020)."""

    market: MarketParams = field(default_factory=MarketParams)
    m: int = 15
    xi: float = 0.1

    @property
    def prices(self) -> np.ndarray:
        b = benchmarks(self.market)
        lo = b.p_nash.min() - self.xi * (b.p_mono.max() - b.p_nash.min())
        hi = b.p_mono.max() + self.xi * (b.p_mono.max() - b.p_nash.min())
        return np.linspace(lo, hi, self.m)

    def profit_table(self) -> np.ndarray:
        """Profits for every joint action, shape (m,)*n + (n,): table[a_1, ..., a_n, i]."""
        grids = np.meshgrid(*([self.prices] * self.market.n), indexing="ij")
        p = np.stack(grids, axis=-1)
        return profit(p, self.market)
