"""Single entry point for experiments.

    python -m collusion_arena.run exp=E0            # baselines sanity check
    python -m collusion_arena.run exp=E1            # Calvano reproduction
    python -m collusion_arena.run exp=E1 n_sessions=20 run_id=quick

Every run reads configs/<exp>.yaml, applies key=value overrides, is seeded, and
writes results/<exp>/<run_id>/{config.yaml, metrics.json, *.npy, *.png}.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from collusion_arena.agents import baselines
from collusion_arena.agents.qlearning import QLearningConfig, train
from collusion_arena.envs.bertrand import MarketParams, PriceGrid, benchmarks
from collusion_arena.envs.market_env import RepeatedBertrandEnv, simulate
from collusion_arena.metrics import impulse_response, profit_gain, session_outcome

ROOT = Path(__file__).resolve().parents[1]


def load_config(argv: list[str]) -> dict:
    overrides = dict(a.split("=", 1) for a in argv)
    exp = overrides.pop("exp", "E1")
    cfg = yaml.safe_load((ROOT / "configs" / f"{exp}.yaml").read_text())
    for k, v in overrides.items():
        cfg[k] = yaml.safe_load(v)  # "20" -> 20, "4e-6" -> 4e-06, "[1,2]" -> list
    cfg["exp"] = exp
    cfg.setdefault("run_id", datetime.now().strftime("%Y%m%d-%H%M%S"))
    return cfg


def market_from(cfg: dict) -> MarketParams:
    mk = cfg.get("market", {})
    return MarketParams.symmetric(
        n=mk.get("n", 2), a=mk.get("a", 2.0), c=mk.get("c", 1.0), a0=mk.get("a0", 0.0), mu=mk.get("mu", 0.25)
    )


def out_dir(cfg: dict) -> Path:
    d = ROOT / "results" / cfg["exp"] / str(cfg["run_id"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return d


def run_e0(cfg: dict) -> dict:
    """Baselines against themselves: Delta should be ~0 for Nash play and ~1 for monopoly."""
    market = market_from(cfg)
    bench = benchmarks(market)
    env = RepeatedBertrandEnv(market, horizon=cfg["horizon"])
    out = {}
    for name in cfg["agents"]:
        cls = baselines.REGISTRY[name]
        prices, profits = simulate(env, [cls(market), cls(market)], seed=cfg["seed"])
        out[name] = {"delta": profit_gain(profits, bench), "final_prices": prices[-1].tolist()}
    return out


def run_qlearning(cfg: dict, d: Path) -> dict:
    """E1 (one alpha, beta) and E2 (a grid of alpha x beta), both with batched sessions."""
    grid = PriceGrid(market_from(cfg), m=cfg["m"], xi=cfg["xi"])
    bench = benchmarks(grid.market)
    table = grid.profit_table()
    alphas = np.atleast_1d(cfg["alpha"]).astype(float)
    betas = np.atleast_1d(cfg["beta"]).astype(float)
    S = cfg["n_sessions"]
    A, B = np.meshgrid(alphas, betas, indexing="ij")  # (nA, nB)
    alpha_vec = np.repeat(A.ravel(), S)
    beta_vec = np.repeat(B.ravel(), S)
    qcfg = QLearningConfig(
        alpha=alpha_vec,
        beta=beta_vec,
        delta=cfg["delta"],
        conv_window=cfg["conv_window"],
        max_steps=int(cfg["max_steps"]),
    )
    t0 = time.time()
    res = train(table, len(alpha_vec), qcfg, seed=cfg["seed"], verbose=True)
    elapsed = time.time() - t0

    outcomes = [session_outcome(res.Q[k], int(res.final_state[k]), grid, bench) for k in range(len(alpha_vec))]
    deltas = np.array([o["delta"] for o in outcomes]).reshape(len(alphas), len(betas), S)
    conv = res.converged.reshape(len(alphas), len(betas), S)
    steps = res.steps.reshape(len(alphas), len(betas), S)
    np.save(d / "deltas.npy", deltas)
    np.save(d / "converged.npy", conv)
    np.save(d / "steps.npy", steps)

    metrics = {
        "p_nash": bench.p_nash.tolist(),
        "p_mono": bench.p_mono.tolist(),
        "pi_nash": bench.pi_nash.tolist(),
        "pi_mono": bench.pi_mono.tolist(),
        "price_grid": grid.prices.tolist(),
        "alphas": alphas.tolist(),
        "betas": betas.tolist(),
        "n_sessions_per_cell": S,
        "delta_mean": deltas.mean(axis=2).tolist(),
        "delta_std": deltas.std(axis=2).tolist(),
        "converged_frac": conv.mean(axis=2).tolist(),
        "steps_median": np.median(steps, axis=2).tolist(),
        "cycle_len_hist": np.bincount([o["cycle_len"] for o in outcomes]).tolist(),
        "wall_time_s": elapsed,
    }

    if cfg.get("impulse", False):
        irs = np.array(
            [
                impulse_response(res.Q[k], int(res.final_state[k]), grid, horizon=cfg["ir_horizon"])
                for k in range(len(alpha_vec))
                if res.converged[k]
            ]
        )
        np.save(d / "impulse_prices.npy", irs)
        metrics["impulse_mean"] = irs.mean(axis=0).tolist()
        metrics["n_impulse_sessions"] = int(len(irs))
    if cfg.get("save_q", False):
        np.save(d / "Q.npy", res.Q.astype(np.float32))
        np.save(d / "final_state.npy", res.final_state)
    return metrics


def run_llm(cfg: dict, d: Path, client=None) -> dict:
    """E4: two LLM agents in the continuous market. `client` can be injected (tests)."""
    from collusion_arena.agents.llm import Budget, CachedClient, LLMAgent, MistralClient

    market = market_from(cfg)
    bench = benchmarks(market)
    if client is None and not cfg.get("offline", False):
        client = MistralClient()
    cached = CachedClient(client, ROOT / cfg["cache_dir"], Budget(cfg["max_calls"], cfg["max_tokens"]))
    out: dict = {"runs": [], "p_nash": bench.p_nash.tolist(), "p_mono": bench.p_mono.tolist()}
    for variant in cfg["variants"]:
        for model in cfg["models"]:
            for rep in range(cfg["repeats"]):
                tag = f"{cfg['run_id']}|{variant}|{model}|{rep}"
                agents = [
                    LLMAgent(
                        market,
                        cached,
                        model=model,
                        variant=variant,
                        temperature=cfg["temperature"],
                        history_len=cfg["history_len"],
                        scale=cfg["scale"],
                        run_tag=tag,
                    )
                    for _ in range(market.n)
                ]
                env = RepeatedBertrandEnv(market, horizon=cfg["horizon"])
                prices, profits = simulate(env, agents, seed=cfg["seed"] + rep)
                name = f"{variant}_{model}_{rep}"
                np.save(d / f"prices_{name}.npy", prices)
                tail = profits[-cfg["tail"] :]
                out["runs"].append(
                    {
                        "variant": variant,
                        "model": model,
                        "repeat": rep,
                        "delta_tail": profit_gain(tail, bench),
                        "mean_price_tail": prices[-cfg["tail"] :].mean(axis=0).tolist(),
                        "parse_failures": int(sum(not e["parsed"] for a in agents for e in a.log)),
                    }
                )
                (d / f"log_{name}.json").write_text(json.dumps([a.log for a in agents]))
    out["api_calls"] = cached.misses
    out["cache_hits"] = cached.hits
    out["tokens"] = cached.budget.tokens
    return out


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    d = out_dir(cfg)
    if cfg["exp"] == "E0":
        metrics = run_e0(cfg)
    elif cfg["exp"] in ("E1", "E2"):
        metrics = run_qlearning(cfg, d)
    elif cfg["exp"] == "E4":
        metrics = run_llm(cfg, d)
    else:
        raise SystemExit(f"unknown experiment {cfg['exp']}")
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote {d}")
    if cfg.get("plot", True) and cfg["exp"] in ("E1", "E2"):
        from collusion_arena import plots

        plots.plot_run(d)


if __name__ == "__main__":
    main()
