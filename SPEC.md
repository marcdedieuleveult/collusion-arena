# Algorithmic Collusion Arena — project spec

> Working name: `collusion-arena`. Owner: Marc de Dieuleveult. Written Dec 29, 2026, for a first public version around Jan 18, 2027.
> This file is meant to live at the root of the repo, as `SPEC.md`, and to be read by both humans and coding agents. Items marked **[verify]** must be checked against the original paper before being relied on.

## 1. One-line pitch

A reproducible arena where pricing agents compete in a repeated Bertrand oligopoly: tabular Q-learning, deep RL and LLM agents. It does two things:
- **Measure** whether these agents learn tacit collusion.
- **Detect** collusion online, with anytime-valid statistical tests.

## 2. Why this project

- **The phenomenon is established.** Calvano et al. (AER 2020) showed that Q-learning pricing agents learn supracompetitive prices without communicating, and sustain them with punishment strategies. Fish, Gonczarowski & Shorrer (2024–2026) showed the same for LLM pricing agents, and that prompt wording changes how much they collude. Recent work extends this to markets of heterogeneous language models (arXiv 2610.11256, Oct 2026). **[read before starting, so as to position the project]**
- **The gap I want to fill:** a single open benchmark that puts tabular RL, deep RL and LLM agents in the *same* markets, mixed together. On top of it, an **online detector**: an e-process, or test supermartingale, that flags collusion as soon as the evidence is strong enough, with a guaranteed false-alarm rate at all times. The detector draws on anytime-valid inference, as in Gauthier et al., *Anytime Detection of Strategic Deviations*, ICML 2026.
- **Fit with my profile:** game theory, plus RL, plus probability (martingales). It is relevant to Mistral (LLM agents, evaluation), to SIERRA (Jordan and Gauthier) and to quant roles.

## 3. Research questions

1. **Reproduction.** Do tabular Q-learners reproduce the Calvano result, in terms of profit gain and punishment after a deviation?
2. **Deep RL.** Do deep RL agents (DQN, PPO, with memory of past prices) collude more or less than tabular agents? How does this depend on exploration?
3. **LLM agents.** Do LLM agents collude, and how sensitive are they to the prompt? I plan to use the Mistral API, at a small budget.
4. **Mixed markets.** What happens when an LLM competes with a Q-learner? Who leads, and who gets exploited?
5. **Detection, the original part.** Can we build an anytime-valid test that detects collusion from observed prices and profits only, without access to agent internals? What is the detection delay as a function of $\Delta$, and what is the false-alarm rate on competitive baselines?

## 4. The economic model (environment)

**Repeated differentiated-product Bertrand game with logit demand,** following Calvano et al. (2020).

- **Players and prices:** $n$ firms ($n=2$ by default) choose prices $p_{i,t}$ at each period $t$.
- **Demand:**
$$q_i=\frac{e^{(a_i-p_i)/\mu}}{\sum_{j=1}^n e^{(a_j-p_j)/\mu}+e^{a_0/\mu}}.$$
- **Profit:** $\pi_i=(p_i-c_i)\,q_i$.
- **Default parameters** (Calvano): $a_i=2$, $a_0=0$, $c_i=1$, $\mu=0.25$. **[verify]**
- **Benchmarks, computed numerically:**
  - the static **Nash price** $p^N$: fixed point of the best responses (expected around 1.47 for $n=2$) **[verify]** ;
  - the **joint-monopoly price** $p^M$: maximizer of total profit (expected around 1.93 for $n=2$) **[verify]**.
- **Key metric: average profit gain**
$$\Delta=\frac{\bar\pi-\pi^N}{\pi^M-\pi^N},$$
  with $\Delta=0$ for competitive play and $\Delta=1$ for full collusion.
- **Discretized version for tabular agents:** $m$ prices, evenly spaced on $[p^N-\xi(p^M-p^N),\ p^M+\xi(p^M-p^N)]$, with $m=15$ and $\xi=0.1$ in Calvano. **[verify]** The state is the vector of last-period prices (memory $k=1$).
- **Continuous version for deep RL and LLM agents:** prices in an interval. Observation: own and rivals' last $k$ prices, quantities and profits.
- **Interface:** a PettingZoo `ParallelEnv`, so that any agent type can plug in.

## 5. Agents

| Agent | Description | Notes |
|---|---|---|
| `Competitive` | Always plays $p^N$ | sanity baseline, $\Delta\approx0$ |
| `Monopoly` | Always plays $p^M$ | upper bound |
| `MyopicBR` | Best response to rivals' last prices | should converge to Nash |
| `TitForTat` / `GrimTrigger` | Hand-coded collusive strategies | positive controls for the detector |
| `QLearner` | Tabular Q-learning, ε-greedy with decaying ε (Calvano setup) | reproduction target |
| `DQNAgent` | Deep Q-network over the discretized prices | |
| `PPOAgent` | PPO with continuous or discrete prices | own implementation or CleanRL-style single file |
| `LLMAgent` | Mistral API (and others, optional). Prompt: market description, history and an output format; parses the price | cache every call; hard budget cap; temperature control |

## 6. Experiments

- **E1, reproduction.** Two Q-learners: distribution of $\Delta$ over many seeds, and an impulse-response plot (force a one-period deviation, then watch the punishment and the return to cooperation).
- **E2, exploration sweep.** $\Delta$ as a function of the exploration decay and of the learning rate (a heatmap).
- **E3, deep RL.** DQN and PPO against each other and against Q-learners.
- **E4, LLM agents.** Two or three prompt variants, two or three models, and several runs of around 300 periods each, within budget.
- **E5, mixed markets.** LLM against Q-learner, PPO against Q-learner: who earns what?
- **E6, detection.** Run the detector on all runs above. Report the ROC-like trade-off (detection delay against false alarms) on competitive baselines (`Competitive`, `MyopicBR`) versus collusive ones (`GrimTrigger`, converged Q-learners).

## 7. The detector (to be designed with care, research part)

- **Goal:** a sequential test of
  - $H_0$: "the market is competitive",
  - $H_1$: "supracompetitive coordination".
- **First idea, to refine:** define per-period statistics $X_t\in[-1,1]$ measuring the excess of observed profits over the static-Nash benchmark, for example $X_t=(\pi_t-\pi^N)/(\pi^M-\pi^N)$, clipped. Under $H_0$, formalized as something like $\mathbb E[X_t\mid\mathcal F_{t-1}]\le\varepsilon$, the betting process
$$K_t=\prod_{s\le t}\big(1+\lambda_s(X_s-\varepsilon)\big),\qquad \lambda_s\ \text{predictable},$$
  is a nonnegative supermartingale. By Ville's inequality, rejecting when $K_t\ge1/\alpha$ controls the false-alarm probability at level $\alpha$, uniformly over time.
- **Open questions for me, the math:**
  - $H_0$ above is too crude: learning agents can price above Nash *transiently* while exploring. What is the right null hypothesis? Candidates: the profit gain over a window, or the response to deviations (punishment is the signature of collusion, not just high prices).
  - How should $\varepsilon$ be chosen?
  - Should the betting fraction be adaptive (as in Waudby-Smith & Ramdas)?
- **Deliverable:** the detector as a small, tested library function, plus a note (2–3 pages, LaTeX) stating the test and its validity proof.

## 8. Engineering requirements (for the coding agent)

- **Stack:** Python ≥3.11, `uv` for environments, `numpy`, `torch`, `pettingzoo`, `gymnasium`, `hydra` or plain YAML configs, `pytest`, `ruff`, `matplotlib`. GitHub Actions CI (lint and tests).
- **Repo layout:**
```
collusion_arena/
  envs/bertrand.py        # logit demand, Nash/monopoly solvers, PettingZoo env
  agents/{baselines,qlearning,dqn,ppo,llm}.py
  detect/eprocess.py      # anytime-valid detector
  metrics.py              # Delta, impulse response, price paths
  run.py                  # one entry point: python -m collusion_arena.run exp=E1
configs/  experiments/  results/  tests/  site/ (Vercel)
```
- **Reproducibility:** every run is driven by a config, seeded, and writes `results/<exp>/<run_id>/{config.yaml,metrics.json,prices.npy}`.
- **Tests that must exist:**
  - Nash solver: the best-response fixed point is reached, and the first-order conditions hold;
  - demand shares sum to at most 1;
  - $\Delta=0$ for (Competitive, Competitive) and $\Delta=1$ for (Monopoly, Monopoly);
  - `MyopicBR` converges to Nash;
  - detector false-alarm rate is ≤ α on simulated null data;
  - LLM agent parses malformed outputs safely.
- **LLM calls:** API key read from an env var (never committed), on-disk cache keyed by the prompt hash, budget cap in the config, default model a small Mistral model.
- **Performance:** tabular Q-learning runs need many periods. Vectorize with numpy, or use `numba` if needed. Target: one E1 run in under a few minutes on a laptop.

## 9. Website (Vercel)

- **Pages:**
  - Home: the pitch, one hero figure (price paths with a deviation and its punishment), three key results.
  - Interactive results: choose agents, then see $\Delta$ and the price paths.
  - Method (model and detector).
  - About me, with a CV link.
- **Tech:** Next.js (or Astro) static site reading JSON exported from `results/`, deployed from the `site/` folder via Vercel's GitHub integration.
- **Also:** a short blog post, "How I built this with AI coding agents".

## 10. Plan (Jan 7 – Jan 18)

| Days | Milestone | Done when |
|---|---|---|
| D1 | Repo, CI, `CLAUDE.md`, environment + solvers + tests | Tests pass; $p^N$, $p^M$ printed and checked |
| D2–3 | Baselines, Q-learning, E1 reproduction | Δ distribution and impulse-response plot |
| D4 | E2 sweep | Heatmap |
| D5–6 | DQN/PPO, E3 | Comparison table |
| D7 | LLM agent, E4 (small budget) | 2 prompts × 2 models |
| D8 | Mixed markets E5 | Results table |
| D9–10 | Detector (math note + code), E6 | False-alarm and delay plots |
| D11–12 | README with figures, website on Vercel, blog post | Public link working |

## 11. Working rules for coding agents (copy into `CLAUDE.md`)

- Read `SPEC.md` first. Work milestone by milestone. Propose a plan before writing code, and wait for approval on design decisions.
- Small, reviewable changes, with tests for every new module. Run `pytest` and `ruff` before declaring a task done.
- Never invent results. Every number in the README or on the site must come from `results/`.
- Do not change the economic model or the detector's math without asking Marc. Those are his decisions.
- Never commit secrets. LLM API keys come from env vars.

## 12. References to read first

- Calvano, Calzolari, Denicolò, Pastorello, *Artificial Intelligence, Algorithmic Pricing, and Collusion*, AER 110(10), 2020.
- Fish, Gonczarowski, Shorrer, *Algorithmic Collusion by Large Language Models*, arXiv:2404.00806.
- *Who Leads and Who Collects: Algorithmic Collusion in Markets of Heterogeneous Language Models*, arXiv:2610.11256 (Oct 2026). **[read: closest prior work for question 4]**
- Gauthier, Bach, Jordan et al., *Anytime Detection of Strategic Deviations in Multi-Agent Systems*, ICML 2026 (my summary is in the vault).
- Ramdas et al., the survey on game-theoretic statistics and e-values (test supermartingales, Ville's inequality).
