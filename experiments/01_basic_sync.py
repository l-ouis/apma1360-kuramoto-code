"""Basic synchronization demo: circle snapshots, r(t), and phase spaghetti."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from kuramoto_code.model import sample_frequencies, simulate
from kuramoto_code.plotting import (
    plot_order_parameter,
    plot_phase_evolution,
    plot_phases_on_circle,
)
from kuramoto_code.style import apply_plot_style


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("figures"), help="PNG output directory")
    p.add_argument("--seed", type=int, default=0, help="RNG seed")
    p.add_argument("--n", type=int, default=200, help="Number of oscillators")
    p.add_argument("--k", type=float, default=12.0, help="Coupling strength K")
    p.add_argument("--t-end", type=float, default=40.0, help="Integration end time")
    p.add_argument("--n-steps", type=int, default=2000, help="Number of time samples")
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
    rng = np.random.default_rng(args.seed)
    omega = sample_frequencies(args.n, distribution="cauchy", scale=1.0, rng=rng)
    sim = simulate(omega, args.k, t_end=args.t_end, n_steps=args.n_steps, rng=rng)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    plot_phases_on_circle(sim.theta[0], ax=axes[0, 0])
    axes[0, 0].set_title(f"t = {sim.t[0]:.1f}, r = {sim.r[0]:.3f}")
    plot_phases_on_circle(sim.theta[-1], ax=axes[0, 1])
    axes[0, 1].set_title(f"t = {sim.t[-1]:.1f}, r = {sim.r[-1]:.3f}")
    plot_order_parameter(sim, ax=axes[1, 0])
    plot_phase_evolution(sim, ax=axes[1, 1])
    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    should_save = args.save or is_agg
    if should_save:
        fig.savefig(args.output_dir / "01_basic_sync.png", dpi=args.dpi)

    if not args.no_show and not is_agg:
        plt.show()
    plt.close(fig)

    if args.verbose:
        print(f"01_basic_sync: elapsed {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
