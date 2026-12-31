# Instructions for coding agents

Project owner: Marc de Dieuleveult. Read `SPEC.md` first, then `DECISIONS.md`.

## Working rules
- Work milestone by milestone (SPEC §10). Propose a plan before writing code; wait for approval on design decisions. When the owner is away, take the most reasonable default, and record it in `DECISIONS.md` with status `PROPOSED` so it can be reviewed.
- Small, reviewable changes, one topic per commit, with tests for every new module.
- Before declaring a task done: `ruff check . && ruff format --check . && pytest -q`.
- Never invent results. Every number in the README or on the site must come from a file in `results/`.
- Do not change the economic model or the detector's math without asking Marc. Those are his decisions.
- Never commit secrets. LLM API keys come from environment variables.

## Map of the code
- `collusion_arena/envs/bertrand.py`: logit demand, profits, best response, Nash and monopoly solvers, price grid.
- `collusion_arena/envs/market_env.py`: multi-agent repeated game (PettingZoo ParallelEnv-style API) and `simulate`.
- `collusion_arena/agents/baselines.py`: Competitive, Monopoly, MyopicBR, GrimTrigger, TitForTat.
- `collusion_arena/agents/qlearning.py`: tabular Q-learning, vectorized over independent sessions.
- `collusion_arena/agents/llm.py`: LLM pricing agent, Mistral client, on-disk cache, budget, robust price parser.
- `collusion_arena/metrics.py`: profit gain Δ, limit cycles, impulse responses.
- `collusion_arena/run.py`: `python -m collusion_arena.run exp=E1 [key=value ...]`, configs in `configs/`.
- `collusion_arena/plots.py`: figures, read only from `results/`.

## Commands
```bash
uv venv && uv pip install -e ".[dev]"
pytest -q
python -m collusion_arena.run exp=E0                      # baselines, seconds
python -m collusion_arena.run exp=E1 n_sessions=10 run_id=quick   # ~1-2 min
python -m collusion_arena.run exp=E1                      # full reproduction, ~3 min
python -m collusion_arena.run exp=E2                      # alpha x beta sweep, ~10 min
MISTRAL_API_KEY=... python -m collusion_arena.run exp=E4  # LLM agents, costs money: check configs/E4.yaml
```
