"""Figures for a results directory. Every number plotted is read from results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402


def plot_run(d: Path) -> None:
    d = Path(d)
    m = json.loads((d / "metrics.json").read_text())
    deltas = np.load(d / "deltas.npy")
    pn, pm = m["p_nash"][0], m["p_mono"][0]

    if deltas.shape[:2] == (1, 1):  # E1: a single (alpha, beta)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.hist(deltas.ravel(), bins=20, color="#4C72B0", edgecolor="white")
        ax.axvline(deltas.mean(), color="k", ls="--", lw=1, label=f"mean Δ = {deltas.mean():.2f}")
        ax.set_xlabel("profit gain Δ (0 = Nash, 1 = monopoly)")
        ax.set_ylabel("sessions")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(d / "delta_hist.png", dpi=150)
        plt.close(fig)
    else:  # E2: heatmap of mean Delta
        mean = np.array(m["delta_mean"])
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        im = ax.imshow(mean, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(m["betas"])), [f"{b:.1e}" for b in m["betas"]])
        ax.set_yticks(range(len(m["alphas"])), [f"{a:.2f}" for a in m["alphas"]])
        ax.set_xlabel("β (exploration decay)")
        ax.set_ylabel("α (learning rate)")
        for i in range(mean.shape[0]):
            for j in range(mean.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{mean[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="w" if mean[i, j] < 0.6 else "k",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, label="mean Δ")
        fig.tight_layout()
        fig.savefig(d / "delta_heatmap.png", dpi=150)
        plt.close(fig)

    if "impulse_mean" in m:
        ir = np.array(m["impulse_mean"])
        t = np.arange(len(ir)) - 3
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.plot(t, ir[:, 0], "o-", label="deviating firm", ms=4)
        ax.plot(t, ir[:, 1], "s-", label="rival", ms=4)
        ax.axhline(pn, color="gray", ls=":", lw=1)
        ax.axhline(pm, color="gray", ls="--", lw=1)
        ax.text(t[-1], pn, " Nash", va="center", fontsize=8)
        ax.text(t[-1], pm, " monopoly", va="center", fontsize=8)
        ax.axvline(0, color="r", lw=0.8, alpha=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("periods after the one-shot deviation")
        ax.set_ylabel("price (average over sessions)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(d / "impulse_response.png", dpi=150)
        plt.close(fig)
