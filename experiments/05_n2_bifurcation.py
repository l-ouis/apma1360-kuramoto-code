"""N=2 Kuramoto saddle-node bifurcation diagram, aligned to the worked example.

With ω_1 = ω_0 + Δ and ω_2 = ω_0 - Δ, the phase difference φ = θ_1 - θ_2
satisfies
    dφ/dt = 2Δ - K sin(φ).
Fixed points solve sin(φ*) = 2Δ/K, which has solutions only when K ≥ 2Δ;
the stable branch φ_s = arcsin(2Δ/K) and unstable branch
φ_u = π - arcsin(2Δ/K) collide in a saddle-node bifurcation at K_c = 2Δ.

We plot the bifurcation diagram φ*(K) and overlay simulated locked phases
from ``simulate`` with N=2 as a numerical check of K_c = 2Δ.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from kuramoto_code.model import simulate
from kuramoto_code.style import apply_plot_style
from kuramoto_code.theory import n2_fixed_points


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("figures"), help="PNG output directory")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for θ(0)")
    p.add_argument("--delta", type=float, default=0.5,
                   help="Half-spread Δ in ω_1=ω_0+Δ, ω_2=ω_0-Δ. K_c = 2Δ.")
    p.add_argument("--omega0", type=float, default=0.0, help="Common drift ω_0 (does not affect φ).")
    p.add_argument("--k-max-factor", type=float, default=3.0, help="K grid ends at this × K_c")
    p.add_argument("--n-k", type=int, default=41, help="Number of K samples (simulation)")
    p.add_argument("--t-end", type=float, default=200.0, help="Integration time per K")
    p.add_argument("--n-steps", type=int, default=8000, help="Time samples per simulation")
    p.add_argument("--transient-frac", type=float, default=0.6,
                   help="Discard initial fraction for averaging")
    p.add_argument("--lock-tol", type=float, default=1e-3,
                   help="|⟨φ̇⟩| below this is treated as locked")
    p.add_argument("--dpi", type=int, default=150, help="Saved figure DPI")
    p.add_argument("--save", action="store_true",
                   help="Always write PNG (in addition to Agg auto-save)")
    p.add_argument("--no-show", action="store_true",
                   help="Do not call plt.show() on interactive backends")
    p.add_argument("--verbose", action="store_true", help="Print timing to stderr")
    return p.parse_args()


def measure_run(sim, transient_frac):
    """For one N=2 run, return (φ wrapped to [-π, π], mean dφ/dt).

    φ = θ_1 - θ_2 is unwrapped along time; a linear fit on the tail gives
    slope = ⟨φ̇⟩ and a detrended mean for the locked phase value. Sign
    convention matches the worked example.
    """
    phi = np.unwrap(sim.theta[:, 0] - sim.theta[:, 1])
    cutoff = int(transient_frac * len(sim.t))
    t_tail = sim.t[cutoff:]
    phi_tail = phi[cutoff:]
    slope, _ = np.polyfit(t_tail, phi_tail, 1)
    phi_mean = float(np.mean(phi_tail - slope * t_tail))
    phi_wrapped = (phi_mean + np.pi) % (2 * np.pi) - np.pi
    return phi_wrapped, float(slope)


def main() -> None:
    args = parse_args()
    apply_plot_style()
    t0 = time.perf_counter()

    is_agg = matplotlib.get_backend().lower() == "agg"
    Delta = float(args.delta)
    if Delta <= 0:
        raise SystemExit("--delta must be > 0")
    two_delta = 2.0 * Delta
    K_c = two_delta
    omega = np.array([args.omega0 + Delta, args.omega0 - Delta])

    K_sim = np.linspace(1e-3, args.k_max_factor * K_c, args.n_k)
    K_theory = np.linspace(0.0, args.k_max_factor * K_c, 400)

    phi_stable_th, phi_unstable_th, _ = n2_fixed_points(K_theory, two_delta)

    rng = np.random.default_rng(args.seed)
    theta0 = rng.uniform(0.0, 2 * np.pi, size=2)

    phi_sim = np.empty_like(K_sim)
    dphi_sim = np.empty_like(K_sim)
    for i, K in enumerate(K_sim):
        sim = simulate(omega, float(K), theta0=theta0,
                       t_end=args.t_end, n_steps=args.n_steps)
        phi_sim[i], dphi_sim[i] = measure_run(sim, args.transient_frac)
    locked_mask = np.abs(dphi_sim) < args.lock_tol

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.axvspan(0.0, K_c, color="0.85", alpha=0.35, zorder=0)
    ax.text(0.5 * K_c, np.pi * 0.92, "drift region",
            ha="center", va="top", fontsize=10, color="0.35")

    ax.plot(K_theory, phi_stable_th, "-", color="0.15", lw=2.0,
            label=r"stable: $\varphi_s = \arcsin(2\Delta/K)$")
    ax.plot(K_theory, phi_unstable_th, "--", color="0.15", lw=1.6,
            label=r"unstable: $\varphi_u = \pi - \arcsin(2\Delta/K)$")
    ax.plot(K_sim[locked_mask], phi_sim[locked_mask], "o", color="C0",
            ms=5, alpha=0.85, label="simulation (locked)")

    ax.axvline(K_c, color="0.5", linestyle=":", lw=1.0)
    ax.plot(K_c, np.pi / 2, "o", color="crimson", ms=11, mfc="white",
            mew=2, zorder=6, label=rf"saddle-node, $K_c = 2\Delta = {K_c:.2f}$")

    ax.set_xlabel(r"$K$")
    ax.set_ylabel(r"$\varphi^*$")
    ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_yticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.set_ylim(-0.15, np.pi + 0.15)
    ax.set_title(
        rf"$N=2$ Kuramoto, $\omega_{{1,2}} = \omega_0 \pm \Delta$, "
        rf"$\Delta = {Delta:.2f}$"
    )
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save or is_agg:
        fig.savefig(args.output_dir / "05_n2_bifurcation.png",
                    dpi=args.dpi, bbox_inches="tight")

    if not args.no_show and not is_agg:
        plt.show()
    plt.close(fig)

    if args.verbose:
        print(f"05_n2_bifurcation: elapsed {time.perf_counter() - t0:.2f}s",
              flush=True)


if __name__ == "__main__":
    main()
