# Algorithmic Collusion Arena

A reproducible arena where pricing agents compete in a repeated Bertrand oligopoly with logit demand, to **measure** whether they learn tacit collusion and, next, to **detect** it online with anytime-valid tests.

> Status (v0.1): market model, hand-coded baselines and tabular Q-learning are done, and the Calvano et al. (2020) result is reproduced. Deep RL, LLM agents and the detector are next (see [`SPEC.md`](SPEC.md)).

## The model

$n$ firms set prices $p_i$ every period. Demand is logit with an outside good,

$$q_i=\frac{e^{(a_i-p_i)/\mu}}{\sum_{j} e^{(a_j-p_j)/\mu}+e^{a_0/\mu}},\qquad \pi_i=(p_i-c_i)\,q_i ,$$

with the Calvano baseline $a_i=2$, $a_0=0$, $c_i=1$, $\mu=0.25$. The solvers give the static Nash price $p^N=1.4729$ and the joint-monopoly price $p^M=1.9250$. Collusion is measured by the profit gain

$$\Delta=\frac{\bar\pi-\pi^N}{\pi^M-\pi^N}\in[0,1]\quad(0=\text{competition},\ 1=\text{monopoly}).$$

## Result 1: two Q-learners learn to collude (E1)

Two tabular Q-learners (15 prices, one-period memory, $\alpha=0.15$, $\varepsilon_t=e^{-4\cdot10^{-6}t}$, $\delta=0.95$) play until their greedy strategies are stable for 100,000 periods. Over 100 independent sessions, all converge (median 1.77M periods). The **mean profit gain is $\Delta=0.85$** (sd 0.11), to be compared with $\Delta=0.849$ over 1,000 sessions in Calvano et al. (2020, Table 1).

<img src="docs/figures/delta_hist.png" width="420">

**High prices are not the point. Punishment is.** Starting from the learned collusive outcome, firm 1 deviates once to its best response. Its rival retaliates the next period, prices fall towards Nash, then both firms gradually return to the collusive level. This reward-punishment scheme is what makes the high prices self-enforcing.

<img src="docs/figures/impulse_response.png" width="480">

## Result 2: robust to learning parameters (E2)

Mean $\Delta$ over 20 sessions per cell, for learning rate $\alpha$ and exploration decay $\beta$. Collusion ($\Delta$ between 0.68 and 0.89) appears in every cell. With 20 sessions, differences of about 0.05 between cells are within noise (standard error ≈ 0.03). 3 of 400 sessions hit the 5M-period cap without converging (slowest exploration, $\beta=2\cdot10^{-6}$).

<img src="docs/figures/delta_heatmap.png" width="460">

All numbers above are read from `results/E1/baseline/metrics.json` and `results/E2/sweep/metrics.json`.

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"
pytest -q
python -m collusion_arena.run exp=E0                     # baselines: Delta = 0 (Nash), 1 (monopoly, grim trigger)
python -m collusion_arena.run exp=E1                     # Calvano reproduction, ~2-3 min
python -m collusion_arena.run exp=E2                     # alpha x beta sweep, ~10 min
python -m collusion_arena.run exp=E1 n_sessions=10 alpha=0.1 run_id=my_run   # any override
```

Each run writes `results/<exp>/<run_id>/` with its config, `metrics.json` and figures.

## Roadmap

- [x] Logit Bertrand market, Nash and monopoly solvers, repeated-game env
- [x] Baselines: Competitive, Monopoly, MyopicBR, GrimTrigger, TitForTat
- [x] Tabular Q-learning, E1 reproduction, E2 sweep
- [ ] Deep RL agents (DQN, PPO), E3
- [ ] LLM pricing agents (Mistral API), E4; mixed markets, E5
- [ ] Anytime-valid collusion detector (e-process), E6
- [ ] Website

## References

- E. Calvano, G. Calzolari, V. Denicolò, S. Pastorello, *Artificial Intelligence, Algorithmic Pricing, and Collusion*, American Economic Review 110(10), 2020.
- S. Fish, Y. Gonczarowski, R. Shorrer, *Algorithmic Collusion by Large Language Models*, arXiv:2404.00806.

Built with AI coding agents; design decisions are logged in [`DECISIONS.md`](DECISIONS.md). MIT license.
