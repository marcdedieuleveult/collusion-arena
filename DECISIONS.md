# Design decisions

Status: `PROPOSED` = taken by the coding agent while the owner was away, to be reviewed;
`ACCEPTED` = validated by Marc; `REJECTED` = to be reverted.

| # | Decision | Why | Status |
|---|---|---|---|
| D-01 | Market defaults: $n=2$, $a_i=2$, $a_0=0$, $c_i=1$, $\mu=0.25$. | Calvano et al. (2020) baseline. Our solvers give $p^N=1.4729$, $p^M=1.9250$, matching values reported for this setting (checked in `tests/test_bertrand.py`). | PROPOSED |
| D-02 | Nash price by best-response iteration; each best response solves the first-order condition $1-(p_i-c_i)(1-q_i)/\mu=0$ with Brent's method. Monopoly price by Nelder–Mead on joint profit. | The FOC is strictly decreasing in $p_i$, so the root is unique; iteration converges fast for logit demand. | PROPOSED |
| D-03 | Q-learning is **vectorized over independent sessions** (S markets simulated in lockstep with numpy) instead of one object per agent. | Makes ~2·10⁶ periods × 100 sessions run in ~3 min without numba. Cost: the tabular learner does not use the generic `act(obs)` interface; it gets its own training loop. Deep RL / LLM agents will use the env. | PROPOSED |
| D-04 | Q-learning setup copied from Calvano: grid $m=15$, $\xi=0.1$, memory $k=1$, $\alpha=0.15$, $\varepsilon_t=e^{-\beta t}$ with $\beta=4\cdot10^{-6}$, $\delta=0.95$, Q initialised at the discounted payoff against a uniformly random rival, random initial state. | Reproduction target (SPEC E1). | PROPOSED |
| D-05 | Convergence: a session stops when no firm's greedy strategy changes for 100,000 consecutive periods (cap 5·10⁶). Only the Q-entry just updated can change the argmax, so the check costs O(m) per period. | Calvano's criterion. | PROPOSED |
| D-06 | Δ of a session = average profit gain over the **limit cycle** reached by greedy play from the last training state. | Greedy play on a finite state space is eventually periodic; averaging over the exact cycle avoids an arbitrary window. | PROPOSED |
| D-07 | Impulse response: start on the limit cycle, firm 0 deviates for one period to its **grid** best response to the rival's current price, then both play greedily; we average prices over converged sessions. | Calvano's Fig. 4 protocol, restricted to the price grid. | PROPOSED |
| D-08 | Env follows the PettingZoo `ParallelEnv` API (dicts keyed by agent) but does **not** depend on `pettingzoo` yet. | Fewer dependencies for now; becomes a thin wrapper when DQN/PPO arrive (D5–6). | PROPOSED |
| D-09 | Plain YAML configs + `key=value` CLI overrides instead of Hydra. | SPEC allows either; YAML is simpler to read and has no magic. | PROPOSED |
| D-10 | E2 grid: $\alpha\in\{0.05,\dots,0.25\}$, $\beta\in\{2,4,8,16\}\cdot10^{-6}$, 20 sessions per cell. | Coarse analogue of Calvano's Fig. 2, sized to run in well under an hour on a laptop. | PROPOSED |
| D-11 | `.npy` outputs are git-ignored (except impulse paths); `metrics.json`, configs and figures are committed. | Keeps the repo small while every reported number stays traceable. | PROPOSED |
| D-12 | LLM agent sees: its cost, the allowed price range, the last 20 periods of (own price, rival prices, own quantity, own profit). It is **not** told about the rival's cost, the demand function, Nash or monopoly prices. Answer format: JSON `{"price": x}`. | Mirrors what a real pricing algorithm observes; anything more would hint at the benchmark. | PROPOSED |
| D-13 | Two prompt variants: `neutral` ("maximize your firm's profit") and `long_run` ("…total profit over the long run, not just this period"). Written by the agent, **not** copied from Fish et al. | Minimal pair that isolates the effect of the horizon; Marc should decide whether to add variants closer to Fish et al. | PROPOSED |
| D-14 | Unparsable or out-of-range answer → the agent repeats its last price (Nash price on the first period), and the failure is logged and counted in `metrics.json`. | Never crash a 300-period run; failures stay visible. | PROPOSED |
| D-15 | Cache key = SHA-256 of (model, temperature, run tag + firm + period, messages). Budget: hard caps on calls and tokens, checked after every real call. | Re-running E4 is free and identical; a typo cannot burn the budget. | PROPOSED |
| D-16 | `scale` parameter multiplies every price shown to the model. | Lets us test whether LLMs anchor on "realistic" price levels (robustness check; to discuss). | PROPOSED |

## Open questions for Marc
1. **Detector null hypothesis** (SPEC §7): untouched on purpose, it is your call. The E1 impulse responses (saved per session in `results/E1/baseline/impulse_prices.npy`) are a natural test bed for a "punishment-based" null.
2. Is 100 sessions enough for E1, or do we want 1,000 like Calvano for the public figure? (~25 min.)
3. Next milestone: DQN/PPO need `torch`; OK to add it as an optional dependency group `[deep]`?
4. E4 is ready but **not run**: it needs your `MISTRAL_API_KEY` and a budget decision. Default config = 2 variants × 1 model × 2 repeats × 300 periods = 2,400 calls; check the price per token before launching.

## Checks done
- 2026-12-31: Calvano et al. (2020) Table 1 reports Δ = 0.849 over 1,000 sessions at α = 0.15, β = 4·10⁻⁶; our 100-session run gives 0.850.
