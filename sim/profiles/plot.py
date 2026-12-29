"""Total load and PV for one summer and one winter week."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from sim.config import Config
from sim.feeders.base import FeederModel

LOAD, PV, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def plot_weeks(cfg: Config, feeder: FeederModel, load_p: pd.DataFrame, pv_p: pd.DataFrame, path: Path):
    weeks = cfg.require("profiles.plot_weeks")
    fig, axes = plt.subplots(len(weeks), 1, figsize=(10, 6.2), sharey=True, layout="constrained")
    for ax, (label, start) in zip(axes, weeks.items()):
        t0 = pd.Timestamp(start)
        for frame, color, name in ((load_p, LOAD, "Total load"), (pv_p, PV, "Total PV")):
            s = frame.sum(axis=1).loc[t0 : t0 + pd.Timedelta(days=7)] * feeder.s_base_mva
            ax.plot(s.index, s.to_numpy(), color=color, lw=2, label=name)
        ax.set_title(f"{label.capitalize()} week from {t0:%d %B %Y}", loc="left", color=INK, fontsize=11)
        ax.set_xlim(t0, t0 + pd.Timedelta(days=7))
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Power (MW)", color=MUTED)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        ax.tick_params(axis="x", pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    axes[0].legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1), labelcolor=INK)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
