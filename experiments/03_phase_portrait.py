"""Phase-space style plot: d theta_i/dt vs theta_i for a few oscillators."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kuramoto_code.model import critical_coupling_cauchy, sample_frequencies, simulate
from kuramoto_code.plotting import plot_theta_dot_vs_theta
from kuramoto_code.style import apply_plot_style


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("figures"), help="PNG output directory")
    p.add_argument("--seed", type=int, default=0, help="RNG seed")
    p.add_argument("--n", type=int, default=200, help="Number of oscillators")
    p.add_argument("--gamma", type=float, default=1.0, help="Cauchy/Lorentzian scale γ")
    p.add_argument(
        "--k-factor",
        type=float,
        default=1.5,
        help="Coupling as multiple of K_c = 2γ (default: 1.5)",
    )
    p.add_argument("--t-end", type=float, default=45.0, help="Integration end time")
    p.add_argument("--n-steps", type=int, default=3000, help="Number of time samples")
    p.add_argument("--dpi", type=int, default=150, help="Saved figure DPI")
    p.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=[0, 1, 2, 7],
        help="Oscillator indices to plot",
    )
    p.add_argument("--subsample", type=int, default=2, help="Plot every n-th time point")
    p.add_argument("--verbose", action="store_true", help="Print timing to stderr")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_plot_style()
    t0 = time.perf_counter()

    gamma = float(args.gamma)
    K_c = critical_coupling_cauchy(gamma)
    K = float(args.k_factor) * K_c

    rng = np.random.default_rng(args.seed)
    omega = sample_frequencies(args.n, distribution="cauchy", scale=gamma, rng=rng)
    sim = simulate(omega, K, t_end=args.t_end, n_steps=args.n_steps, rng=rng)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    _, ax = plt.subplots(figsize=(6, 4))
    plot_theta_dot_vs_theta(sim, ax=ax, indices=args.indices, subsample=args.subsample)
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(args.output_dir / "03_phase_portrait.png", dpi=args.dpi)
    plt.close(fig)

    if args.verbose:
        print(f"03_phase_portrait: elapsed {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
