"""3x4 unit-circle grid: rows are increasing K, columns are increasing time.

All three runs share the same natural frequencies and initial phases so
visual differences across rows are due to coupling strength alone. K values
default to multiples of the analytic Lorentzian critical coupling
K_c = 2*gamma, spanning subcritical through moderately supercritical.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from kuramoto_code.model import critical_coupling_cauchy, sample_frequencies, simulate
from kuramoto_code.plotting import plot_phases_on_circle
from kuramoto_code.style import apply_plot_style


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("figures"), help="PNG output directory")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for ω and θ(0)")
    p.add_argument("--n", type=int, default=200, help="Number of oscillators")
    p.add_argument("--gamma", type=float, default=1.0, help="Cauchy/Lorentzian scale γ")
    p.add_argument(
        "--k-factors",
        type=float,
        nargs=3,
        default=(0.25, 1.25, 2),
        metavar=("F1", "F2", "F3"),
        help="Three multiples of K_c = 2γ to use as rows (subcritical → supercritical).",
    )
    p.add_argument("--t-end", type=float, default=40.0, help="Integration end time")
    p.add_argument("--n-steps", type=int, default=2000, help="Number of time samples")
    p.add_argument(
        "--t-frac",
        type=float,
        nargs=4,
        default=(0.0, 0.05, 0.25, 1.0),
        metavar=("F1", "F2", "F3", "F4"),
        help="Four fractions of t_end at which to snapshot the phases (columns).",
    )
    p.add_argument("--dpi", type=int, default=150, help="Saved figure DPI")
    p.add_argument(
        "--save",
        action="store_true",
        help="Always write PNG to output-dir (in addition to Agg auto-save)",
    )
    p.add_argument("--no-show", action="store_true", help="Do not call plt.show() on interactive backends")
    p.add_argument("--verbose", action="store_true", help="Print timing to stderr")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_plot_style()
    t0 = time.perf_counter()

    is_agg = matplotlib.get_backend().lower() == "agg"
    gamma = float(args.gamma)
    K_c = critical_coupling_cauchy(gamma)
    K_values = np.asarray(args.k_factors, dtype=float) * K_c
    t_fracs = np.clip(np.asarray(args.t_frac, dtype=float), 0.0, 1.0)

    # Share ω and θ(0) across all K so rows differ only by coupling.
    rng = np.random.default_rng(args.seed)
    omega = sample_frequencies(args.n, distribution="cauchy", scale=gamma, rng=rng)
    theta0 = rng.uniform(0.0, 2 * np.pi, size=args.n)

    fig, axes = plt.subplots(3, 4, figsize=(11, 8.5))

    snapshot_indices = np.clip(
        np.round(t_fracs * (args.n_steps - 1)).astype(int), 0, args.n_steps - 1
    )

    for row, K in enumerate(K_values):
        sim = simulate(
            omega, float(K), theta0=theta0, t_end=args.t_end, n_steps=args.n_steps
        )
        for col, ti in enumerate(snapshot_indices):
            ax = axes[row, col]
            plot_phases_on_circle(sim.theta[ti], ax=ax, show_mean=True)
            r_t = float(sim.r[ti])
            ax.set_title(f"r = {r_t:.3f}", fontsize=10)
            if row == 0:
                ax.text(
                    0.5,
                    1.18,
                    f"t = {sim.t[ti]:.1f}",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                )
            if col == 0:
                ax.text(
                    -0.22,
                    0.5,
                    rf"$K = {K:.2f}$" + "\n" + rf"$({args.k_factors[row]:.2f}\,K_c)$",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                )

    fig.tight_layout(rect=(0.04, 0.0, 1.0, 1.0))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save or is_agg:
        fig.savefig(args.output_dir / "04_K_circle_grid.png", dpi=args.dpi, bbox_inches="tight")

    if not args.no_show and not is_agg:
        plt.show()
    plt.close(fig)

    if args.verbose:
        print(f"04_K_circle_grid: elapsed {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
