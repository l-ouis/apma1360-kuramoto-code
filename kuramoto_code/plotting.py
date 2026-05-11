from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from kuramoto_code.model import kuramoto_rhs_trajectory, order_parameter


def plot_phases_on_circle(theta, ax=None, show_mean=True):
    """Scatter oscillator phases on the unit circle at a single time."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="gray", lw=1))
    ax.scatter(np.cos(theta), np.sin(theta), s=20, alpha=0.7)
    if show_mean:
        r, psi = order_parameter(theta)
        ax.plot([0, r * np.cos(psi)], [0, r * np.sin(psi)], "r-", lw=2)
        ax.plot(r * np.cos(psi), r * np.sin(psi), "ro")
        ax.set_title(f"r = {r:.3f}")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax.figure


def plot_order_parameter(sim, ax=None):
    """Plot r(t) for one simulation."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3))
    ax.plot(sim.t, sim.r)
    ax.set_xlabel("t")
    ax.set_ylabel("r(t)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Order parameter, K = {sim.K:.2f}, N = {sim.theta.shape[1]}")
    return ax.figure


def plot_phase_evolution(sim, ax=None, max_lines=200):
    """Show each oscillator's phase trajectory in time."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3))
    theta = sim.theta
    N = theta.shape[1]
    idx = np.linspace(0, N - 1, min(N, max_lines)).astype(int)
    ax.plot(sim.t, theta[:, idx], alpha=0.5, lw=0.6)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\theta_i(t)$")
    ax.set_title(f"Phases over time, K = {sim.K:.2f}")
    return ax.figure


def plot_transition(
    K_values,
    r_mean,
    ax=None,
    K_c=None,
    r_std=None,
    K_theory=None,
    r_theory=None,
    theory_label=r"OA steady state ($N\to\infty$)",
):
    """Plot mean order parameter vs coupling strength.

    Optionally show std band across seeds and an analytic ``r_theory`` curve.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    K_values = np.asarray(K_values, dtype=float)
    r_mean = np.asarray(r_mean, dtype=float)

    line_mean, = ax.plot(K_values, r_mean, "o-", label=r"$\langle r\rangle$ (sim.)")

    if r_std is not None:
        r_std = np.asarray(r_std, dtype=float)
        lo = np.clip(r_mean - r_std, 0.0, None)
        hi = np.clip(r_mean + r_std, None, 1.0)
        ax.fill_between(
            K_values,
            lo,
            hi,
            color=line_mean.get_color(),
            alpha=0.22,
            label=r"$\pm 1\,\mathrm{std}$ over seeds",
        )

    if K_theory is not None and r_theory is not None:
        ax.plot(
            K_theory,
            r_theory,
            "--",
            color="0.25",
            lw=1.5,
            label=theory_label,
        )

    if K_c is not None:
        ax.axvline(K_c, color="gray", linestyle="--", lw=1.2, label=rf"$K_c = {K_c:.2f}$")

    ax.legend(loc="best")
    ax.set_xlabel("K")
    ax.set_ylabel(r"$\langle r \rangle$")
    ax.set_ylim(0, 1.05)
    ax.set_title("Synchronization transition")
    return ax.figure


def plot_theta_dot_vs_theta(sim, ax=None, indices=None, subsample=1):
    """Phase-space style trajectories: d theta_i / dt vs theta_i for a few oscillators.

    Uses the mean-field RHS evaluated along the simulated trajectory (phases
    stored mod 2π internally). For plotting, each θ_i(t) is ``numpy.unwrap``ped
    along time so the curve is continuous across 2π jumps.

    Oscillators with similar natural frequencies ω_i often trace nearby regions
    in the (θ, θ̇) plane when partially locked; line styles and ω in the legend
    help separate overlapping trajectories.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    theta = sim.theta
    T, N = theta.shape
    if indices is None:
        k = min(4, N)
        indices = np.linspace(0, N - 1, num=k, dtype=int)
    else:
        indices = np.atleast_1d(indices).astype(int, copy=False).tolist()
    thetadot = kuramoto_rhs_trajectory(theta, sim.omega, sim.K)
    step = max(1, int(subsample))
    linestyles = ("-", "--", "-.", ":")
    for j, i in enumerate(indices):
        theta_u = np.unwrap(theta[:, i])
        w = float(sim.omega[i])
        ax.plot(
            theta_u[::step],
            thetadot[::step, i],
            lw=1.0,
            alpha=0.9,
            color=f"C{j % 10}",
            linestyle=linestyles[j % len(linestyles)],
            label=rf"$i={i}$, $\omega_i={w:.3g}$",
        )
    ax.set_xlabel(r"$\theta_i$ (unwrapped in time)")
    ax.set_ylabel(r"$\dot{\theta}_i$")
    # Split title so mathtext is not broken by a stray comma between math segments.
    ax.set_title(
        "Phase-space style\n"
        + r"$\dot{\theta}_i$ vs $\theta_i$ (unwrapped)"
        + "\n"
        + rf"$K = {sim.K:.2f}$",
        fontsize=11,
    )
    ax.legend(loc="upper right", fontsize=7)
    return ax.figure
