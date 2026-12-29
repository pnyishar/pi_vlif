"""One example episode: voltage at a target bus, J(x_hat) and the stage labels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

TRUE, SEEN, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = {"s1": "S1 random meter errors", "s2": "S2 stealthy single step", "s3": "S3 slow ramp",
         "s4": "S4 coordinated buses", "s5": "S5 full campaign"}


def plot_episode(ep, result, est, feeder, base, clean, labels, path):
    """``result``: (scalar results, states) of the estimator on the attacked measurements."""
    pad = max(8, ep.length // 6)
    rows = np.arange(max(0, ep.start - pad), min(len(clean), ep.start + ep.length + pad))
    inside = (rows >= ep.start) & (rows < ep.start + ep.length)
    t = clean.index[rows]
    truth = pd.read_parquet(base / "truth" / "state.parquet").loc[t]
    x = pd.read_parquet(base / "estimation" / "clean_test_states.parquet").to_numpy()[rows].copy()
    J = clean["J"].to_numpy()[rows].copy()
    x[inside], J[inside] = result[1], result[0]["J"].to_numpy()
    vm = est.h.unpack_state(torch.from_numpy(x))[0].numpy()
    true_vm = truth[[f"vm:{n.id}" for n in feeder.nodes]].to_numpy()
    nodes = np.unique(np.concatenate(ep.targets))
    node = int(nodes[np.abs(vm - true_vm)[inside][:, nodes].max(axis=0).argmax()])

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained",
                             height_ratios=[3, 2, 1.4])
    axes[0].plot(t, true_vm[:, node], color=TRUE, lw=2, label="True")
    axes[0].plot(t, vm[:, node], color=SEEN, lw=2, label="Estimated by the operator")
    axes[0].set_ylabel(f"|V| at bus {feeder.nodes[node].bus} (p.u.)", color=MUTED)
    axes[0].legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1), labelcolor=INK)
    axes[0].set_title(NAMES[ep.scenario], loc="left", color=INK, fontsize=12)
    axes[1].plot(t, J, color=TRUE, lw=1.5)
    axes[1].axhline(clean["chi2_threshold"].iloc[0], color=MUTED, lw=1)
    axes[1].annotate("alarm threshold", (t[0], clean["chi2_threshold"].iloc[0]), xytext=(4, 4),
                     textcoords="offset points", color=MUTED, fontsize=9)
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel("J", color=MUTED)
    axes[2].step(t, labels["y_stage"].to_numpy()[rows], where="post", color=TRUE, lw=1.5)
    axes[2].set_yticks(range(5), ["normal", "probe", "ramp", "strike", "cover-up"])
    axes[2].set_ylim(-0.4, 4.4)
    axes[2].set_ylabel("Stage label", color=MUTED)
    locator = mdates.AutoDateLocator()
    axes[2].xaxis.set_major_locator(locator)
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for ax in axes:
        ax.axvspan(clean.index[ep.start], t[inside][-1], color="#f0f0f0", zorder=0, lw=0)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.margins(x=0)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
