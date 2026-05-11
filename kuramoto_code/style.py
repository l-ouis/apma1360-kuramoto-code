"""Shared Matplotlib defaults for experiments and figures."""

from __future__ import annotations

import matplotlib as mpl
from cycler import cycler


def apply_plot_style() -> None:
    """Set rcParams once per process for consistent figure typography and dpi."""
    mpl.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "lines.linewidth": 1.2,
            "axes.prop_cycle": cycler(
                "color",
                ["#0173B2", "#DE8F05", "#029E73", "#CC78BC", "#CA9161", "#949494"],
            ),
        }
    )
