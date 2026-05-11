import matplotlib.pyplot as plt
import numpy as np

from kuramoto import order_parameter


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


def plot_transition(K_values, r_mean, ax=None, K_c=None):
    """Plot mean order parameter vs coupling strength."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(K_values, r_mean, "o-")
    if K_c is not None:
        ax.axvline(K_c, color="gray", linestyle="--", label=f"K_c = {K_c:.2f}")
        ax.legend()
    ax.set_xlabel("K")
    ax.set_ylabel(r"$\langle r \rangle$")
    ax.set_ylim(0, 1.05)
    ax.set_title("Synchronization transition")
    return ax.figure
