"""Tabular Q-learning in the discretized Bertrand game (Calvano et al., 2020).

Design choice: instead of one Python object per agent stepping one market at a
time, we simulate S independent *sessions* at once, vectorized over the first
axis. One session = n Q-learners playing each other until convergence. This is
what makes the ~10^6 periods per session affordable in pure numpy.

Setup (n = 2, memory k = 1):
- state s_t = (a_{1,t-1}, a_{2,t-1}), encoded as a_1 * m + a_2, so m^2 states;
- each firm has its own Q-table Q_i[s, a] of shape (m^2, m);
- exploration: epsilon_t = exp(-beta * t), uniform random action with prob epsilon_t;
- update: Q_i[s, a_i] <- (1 - alpha) Q_i[s, a_i] + alpha (pi_i + delta max_a' Q_i[s', a']);
- initialization: Q_i[s, a] = average over rival actions of pi_i(a, a_-i) / (1 - delta),
  i.e. the discounted payoff against a uniformly random rival;
- convergence: a session stops when no firm's greedy strategy (argmax of its Q-table
  in every state) has changed for `conv_window` consecutive periods.

Only n = 2 is implemented for now (the state encoding is the only n-specific part).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QLearningConfig:
    alpha: float | np.ndarray = 0.15  # learning rate; scalar or one value per session
    beta: float | np.ndarray = 4e-6  # exploration decay; scalar or one value per session
    delta: float = 0.95  # discount factor
    conv_window: int = 100_000  # periods with an unchanged greedy strategy
    max_steps: int = 5_000_000
    chunk: int = 10_000  # random numbers are drawn in chunks of this many periods


@dataclass
class QLearningResult:
    Q: np.ndarray  # (S, 2, m*m, m)
    converged: np.ndarray  # (S,) bool
    steps: np.ndarray  # (S,) period at which each session stopped
    final_state: np.ndarray  # (S,) last state


def init_q(profit_table: np.ndarray, delta: float) -> np.ndarray:
    """Calvano initialization. profit_table has shape (m, m, 2). Returns (2, m*m, m)."""
    m = profit_table.shape[0]
    q1 = profit_table[:, :, 0].mean(axis=1) / (1 - delta)  # firm 1 plays row a, rival random
    q2 = profit_table[:, :, 1].mean(axis=0) / (1 - delta)  # firm 2 plays column a
    Q = np.empty((2, m * m, m))
    Q[0] = q1[None, :]
    Q[1] = q2[None, :]
    return Q


def train(
    profit_table: np.ndarray,
    n_sessions: int,
    cfg: QLearningConfig,
    seed: int = 0,
    verbose: bool = False,
) -> QLearningResult:
    """Run n_sessions independent two-firm Q-learning sessions in parallel."""
    rng = np.random.default_rng(seed)
    m = profit_table.shape[0]
    S = n_sessions
    alpha = np.broadcast_to(np.asarray(cfg.alpha, dtype=float), (S,)).copy()
    beta = np.broadcast_to(np.asarray(cfg.beta, dtype=float), (S,)).copy()
    pi = profit_table.reshape(m * m, 2)  # reward for joint action index a1*m + a2

    Q = np.broadcast_to(init_q(profit_table, cfg.delta), (S, 2, m * m, m)).copy()
    greedy = Q.argmax(axis=-1)  # (S, 2, m*m) current greedy strategy
    state = rng.integers(0, m * m, size=S)  # random initial state
    stable = np.zeros(S, dtype=np.int64)  # periods since last strategy change
    active = np.ones(S, dtype=bool)
    stop_step = np.full(S, cfg.max_steps, dtype=np.int64)
    sess = np.arange(S)
    t = 0
    while t < cfg.max_steps and active.any():
        n = min(cfg.chunk, cfg.max_steps - t)
        u = rng.random((n, S, 2))
        rand_a = rng.integers(0, m, size=(n, S, 2))
        idx = np.flatnonzero(active)
        for k in range(n):
            s = state[idx]
            eps = np.exp(-beta[idx] * (t + k))
            a = greedy[idx, :, s]  # (A, 2)
            explore = u[k, idx] < eps[:, None]
            a = np.where(explore, rand_a[k, idx], a)
            s_new = a[:, 0] * m + a[:, 1]
            r = pi[s_new]  # (A, 2)
            for i in (0, 1):
                target = r[:, i] + cfg.delta * Q[idx, i, s_new].max(axis=-1)
                old = Q[idx, i, s, a[:, i]]
                Q[idx, i, s, a[:, i]] = old + alpha[idx] * (target - old)
            new_greedy = Q[idx, :, s].argmax(axis=-1)  # only state s changed
            changed = (new_greedy != greedy[idx, :, s]).any(axis=1)
            greedy[idx, :, s] = new_greedy
            stable[idx] = np.where(changed, 0, stable[idx] + 1)
            state[idx] = s_new
            done = stable[idx] >= cfg.conv_window
            if done.any():
                stop_step[idx[done]] = t + k + 1
                active[idx[done]] = False
                idx = idx[~done]
                if idx.size == 0:
                    break
        t += n
        if verbose and (t // cfg.chunk) % 50 == 0:
            print(f"t={t:,} active={active.sum()}/{S}", flush=True)
    del sess
    return QLearningResult(Q=Q, converged=~active, steps=stop_step, final_state=state)


def greedy_path(Q: np.ndarray, s0: int, steps: int, m: int, force: dict[int, tuple[int, int]] | None = None):
    """Deterministic greedy play from state s0 for one session.

    Q has shape (2, m*m, m). `force` maps a period index to (firm, action) to impose
    a deviation. Returns the joint actions, shape (steps, 2).
    """
    force = force or {}
    s = s0
    out = np.empty((steps, 2), dtype=np.int64)
    for t in range(steps):
        a = Q[:, s].argmax(axis=-1)
        if t in force:
            i, ai = force[t]
            a[i] = ai
        out[t] = a
        s = a[0] * m + a[1]
    return out


def limit_cycle(Q: np.ndarray, s0: int, m: int) -> np.ndarray:
    """States of the cycle reached by greedy play from s0 (finite state space => a cycle exists)."""
    seen: dict[int, int] = {}
    seq: list[int] = []
    s = s0
    while s not in seen:
        seen[s] = len(seq)
        seq.append(s)
        a = Q[:, s].argmax(axis=-1)
        s = int(a[0] * m + a[1])
    return np.array(seq[seen[s] :])
