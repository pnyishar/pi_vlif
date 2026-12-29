"""Lowest and highest node voltage per day over the year."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from sim.config import Config

HIGH, LOW, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def plot_voltage_range(cfg: Config, state: pd.DataFrame, path: Path):
    vm = state[[c for c in state if c.startswith("vm:")]]
    band = cfg.require("powerflow.voltage_band_pu")
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for series, color, name in ((vm.max(axis=1).resample("D").max(), HIGH, "Daily highest"),
                                (vm.min(axis=1).resample("D").min(), LOW, "Daily lowest")):
        ax.plot(series.index, series.to_numpy(), color=color, lw=2, label=name)
    for limit, dy in zip(band, (-12, 4)):  # labels sit outside the band
        ax.axhline(limit, color=MUTED, lw=1)
        ax.annotate(f"{limit:.2f} limit", (vm.index[0], limit), xytext=(4, dy), textcoords="offset points",
                    color=MUTED, fontsize=9)
    ax.set_title("Lowest and highest node voltage per day", loc="left", color=INK, fontsize=11)
    ax.set_ylabel("|V| (p.u.)", color=MUTED)
    ax.set_xlim(vm.index[0], vm.index[-1])
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1), labelcolor=INK)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
