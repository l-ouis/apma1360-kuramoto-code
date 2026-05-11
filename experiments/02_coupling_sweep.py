"""Coupling sweep vs analytic K_c and OA steady-state r(K) for Cauchy/Lorentzian ω."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kuramoto_code.model import critical_coupling_cauchy, sweep_K_multi_seed
from kuramoto_code.plotting import plot_transition
from kuramoto_code.style import apply_plot_style
from kuramoto_code.theory import lorentzian_oa_steady_state_r


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("figures"), help="PNG output directory")
    p.add_argument("--seed", type=int, default=1, help="Base RNG seed for sweep_K_multi_seed")
    p.add_argument("--n-seeds", type=int, default=6, help="Independent ω draws (std band)")
    p.add_argument("--n", type=int, default=400, help="Oscillators per simulation")
    p.add_argument("--gamma", type=float, default=1.0, help="Cauchy/Lorentzian scale γ")
    p.add_argument("--k-min-factor", type=float, default=0.3, help="K grid starts at this × K_c")
    p.add_argument("--k-max-factor", type=float, default=2.2, help="K grid ends at this × K_c")
    p.add_argument("--n-k", type=int, default=14, help="Number of K points")
    p.add_argument("--t-end", type=float, default=80.0, help="Integration time per K")
    p.add_argument("--n-steps", type=int, default=4000, help="Time samples per simulation")
    p.add_argument("--transient-frac", type=float, default=0.55, help="Discard initial fraction for ⟨r⟩")
    p.add_argument("--dpi", type=int, default=150, help="Saved figure DPI")
    p.add_argument("--no-theory", action="store_true", help="Hide OA theory curve")
    p.add_argument("--verbose", action="store_true", help="Print timing to stderr")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_plot_style()
    t0 = time.perf_counter()

    gamma = float(args.gamma)
    K_c = critical_coupling_cauchy(gamma)
    K_values = np.linspace(args.k_min_factor * K_c, args.k_max_factor * K_c, int(args.n_k))

    if args.n_seeds < 1:
        raise SystemExit("--n-seeds must be >= 1")

    if args.n_seeds == 1:
        from kuramoto_code.model import sweep_K

        K_arr, r_mean, _ = sweep_K(
            K_values,
            args.n,
            t_end=args.t_end,
            n_steps=args.n_steps,
            transient_frac=args.transient_frac,
            distribution="cauchy",
            scale=gamma,
            rng=args.seed,
        )
        r_std = None
    else:
        K_arr, r_mean, r_std = sweep_K_multi_seed(
            K_values,
            args.n,
            int(args.n_seeds),
            base_seed=args.seed,
            t_end=args.t_end,
            n_steps=args.n_steps,
            transient_frac=args.transient_frac,
            distribution="cauchy",
            scale=gamma,
        )

    K_theory = np.linspace(float(K_values[0]), float(K_values[-1]), 200)
    r_theory = lorentzian_oa_steady_state_r(K_theory, gamma)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    _, ax = plt.subplots(figsize=(6, 4))
    plot_transition(
        K_arr,
        r_mean,
        ax=ax,
        K_c=K_c,
        r_std=r_std,
        K_theory=None if args.no_theory else K_theory,
        r_theory=None if args.no_theory else r_theory,
    )
    ax.set_title(
        rf"Cauchy/Lorentzian $\gamma={gamma}$, theory $K_c=2\gamma={K_c:.2f}$, N={args.n}, "
        rf"{args.n_seeds} seed(s)"
    )
    fig = ax.figure
    # Reserve space below axes; footnotes use figure coordinates so they are not clipped.
    fig.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.30)
    line1 = (
        r"$K_c$ is the Lorentzian onset in the $N\to\infty$ limit; "
        r"finite $N$ rounds the transition."
    )
    line2 = (
        "Per seed: same ω and θ(0) for each K "
        "(see sweep_K in kuramoto_code.model)."
    )
    if args.n_seeds > 1:
        line2 += f" Shaded band: ±1 std over {args.n_seeds} independent seeds."
    fig.text(
        0.5,
        0.12,
        line1,
        ha="center",
        va="top",
        fontsize=8,
        style="italic",
        color="0.35",
    )
    fig.text(
        0.5,
        0.055,
        line2,
        ha="center",
        va="top",
        fontsize=8,
        style="italic",
        color="0.35",
    )
    fig.savefig(args.output_dir / "02_coupling_sweep.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    if args.verbose:
        print(
            f"02_coupling_sweep: n_seeds={args.n_seeds} n_k={args.n_k} elapsed {time.perf_counter() - t0:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
