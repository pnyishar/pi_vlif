"""Summary figures of the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIRST, SECOND, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
TESTS = (("chi2", "Chi-square test", FIRST), ("lnr", "Largest normalized residual", SECOND))
NAMES = {"ieee33": "33-bus feeder", "ieee123": "123-bus feeder"}


def _style(ax, ylabel: str | None = None) -> None:
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)


def _finish(fig, handles, path: Path) -> None:
    fig.legend(handles=handles, frameon=False, ncols=len(handles), loc="outside upper right", labelcolor=INK)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _bars(ax, x, values, color, label, spread=None):
    """Bars with their value on top; NaN leaves a gap."""
    bars = ax.bar(x, values, 0.36, color=color, label=label, edgecolor="white", lw=1)
    top = values if spread is None else values + spread
    if spread is not None:
        ax.errorbar(x, values, spread, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    for xi, v, t in zip(x, values, top):
        if np.isfinite(v):
            ax.annotate(f"{v:.0f}" if v >= 10 else f"{v:.1f}", (xi, t), xytext=(0, 3), textcoords="offset points",
                        ha="center", color=INK, fontsize=8)
    return bars


def plot_rates(rates: dict[str, pd.DataFrame], path: Path) -> None:
    """Alarm rate of both tests on normal steps and per scenario, from the single-scenario sets."""
    fig, axes = plt.subplots(1, len(rates), figsize=(10, 4), sharey=True, layout="constrained", squeeze=False)
    for ax, (feeder, r) in zip(axes[0], rates.items()):
        seeds = r[r["set"] != "mixed"].groupby(["scenario", "seed"])[["chi2", "lnr"]].mean() * 100
        names = ["normal", *sorted(s for s in r["scenario"].unique() if s != "normal")]
        x = np.arange(len(names))
        handles = [_bars(ax, x + dx, seeds[t].groupby("scenario").mean()[names].to_numpy(), color, label,
                         seeds[t].groupby("scenario").std(ddof=1)[names].to_numpy())
                   for (t, label, color), dx in zip(TESTS, (-0.19, 0.19))]
        ax.set_xticks(x, ["Normal\n(false alarms)", *names[1:]])
        ax.set_title(NAMES[feeder], loc="left", color=INK, fontsize=11)
        _style(ax, "Steps with an alarm" if ax is axes[0][0] else None)
    _finish(fig, handles, path)


def plot_sensitivity(summary: pd.DataFrame, path: Path) -> None:
    """Detection of S1 against the noise level and the PV share."""
    base = summary[summary["variant"] == "base"].set_index("feeder")
    panels = (("noise", "Noise level (× base)", 1), ("pv", "Installed PV (% of peak load)", 100))
    fig, axes = plt.subplots(len(base), 2, figsize=(10, 6.4), sharey=True, layout="constrained", squeeze=False)
    for row, feeder in zip(axes, base.index):
        for ax, (key, xlabel, scale) in zip(row, panels):
            part = summary[(summary["feeder"] == feeder) & summary["variant"].str.match(f"base|{key}_")].sort_values(key)
            handles = [ax.errorbar(part[key] * scale, part[f"{t}_S1"] * 100, part[f"{t}_S1_std"] * 100, color=color,
                                   label=label, lw=2, marker="o", ms=7, mec="white", capsize=2, elinewidth=1)
                       for t, label, color in TESTS]
            ax.set_xticks(part[key] * scale)
            ax.xaxis.set_major_formatter("{x:g}")
            ax.set_xlabel(xlabel, color=MUTED)
            ax.set_title(NAMES[feeder], loc="left", color=INK, fontsize=11)
            _style(ax, "S1 steps detected" if ax is row[0] else None)
    _finish(fig, handles, path)


def plot_coverage(summary: pd.DataFrame, path: Path) -> None:
    """Share of test steps on which the state estimator still gives a result."""
    feeders = summary["feeder"].unique()
    levels = {f: sorted(summary.loc[(summary["feeder"] == f) & (summary["missing"] > 0), "missing"].unique()) for f in feeders}
    fig, axes = plt.subplots(1, len(feeders), figsize=(10, 3.8), sharey=True, layout="constrained", squeeze=False,
                             width_ratios=[len(levels[f]) + 1 for f in feeders])
    for ax, f in zip(axes[0], feeders):
        part = summary[(summary["feeder"] == f) & (summary["missing"] > 0)].pivot(index="missing", columns="pattern", values="estimated") * 100
        x = np.arange(len(part))
        handles = [_bars(ax, x + dx, part[p].to_numpy(), color, label)
                   for (p, label, color), dx in zip((("random", "Single readings lost at random", FIRST),
                                                     ("bursts", "Device outages of 1 to 8 hours", SECOND)), (-0.19, 0.19))]
        ax.set_xticks(x, [f"{v:.0%} missing" for v in part.index])
        ax.set_xlim(-0.6, len(part) - 0.4)
        ax.set_title(NAMES[f], loc="left", color=INK, fontsize=11)
        _style(ax, "Test steps with an estimate" if ax is axes[0][0] else None)
    _finish(fig, handles, path)
