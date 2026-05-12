"""Kuramoto all-to-all model: simulation helpers and order parameter.

The classical Kuramoto model for N coupled phase oscillators is

    $$ \\frac{d \\theta_i}{d t} = \\omega_i + \\frac{K}{N} * \\sum_j \\sin(\\theta_j - \\theta_i) $$

which, using the order parameter

    $$ r  e^{i \\psi} = \\frac{1}{N} * \\sum_j \\exp(i \\theta_j) $$

gives

    $$ \\frac{d \\theta_i}{d t} = \\omega_i + K  r  \\sin(\\psi - \\theta_i) $$

This is the standard all-to-all Kuramoto model and complex order parameter used
throughout the reviews by Kuramoto (1975), Strogatz (2000), and Acebrón et al.
(2005, Rev. Mod. Phys. 77, 137–185, https://doi.org/10.1103/RevModPhys.77.137).

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


def order_parameter(theta):
    """Complex order parameter r * exp(i*psi) for an array of phases.

    Accepts shape (N,) or (..., N); returns (r, psi) with shapes matching
    the leading dimensions.
    """
    z = np.mean(np.exp(1j * theta), axis=-1)
    return np.abs(z), np.angle(z)


def kuramoto_rhs(theta, omega, K):
    """Right-hand side of the mean-field Kuramoto ODE (single time, shape (N,))."""
    r, psi = order_parameter(theta)
    return omega + K * r * np.sin(psi - theta)


def kuramoto_rhs_trajectory(theta, omega, K):
    """Vectorized RHS for phases with shape (T, N); omega shape (N,); returns (T, N)."""
    theta = np.asarray(theta, dtype=float)
    omega = np.asarray(omega, dtype=float)
    z = np.mean(np.exp(1j * theta), axis=-1)
    r = np.abs(z)
    psi = np.angle(z)
    return omega + K * r[..., np.newaxis] * np.sin(psi[..., np.newaxis] - theta)


def sample_frequencies(N, distribution="cauchy", scale=1.0, mean=0.0, rng=None):
    """Draw N natural frequencies from the requested distribution.

    Cauchy (Lorentzian) frequencies match the usual closed-form K_c = 2γ
    analysis; Gaussian and uniform are common alternatives in the literature.
    """
    rng = np.random.default_rng(rng)
    if distribution == "cauchy":
        return mean + scale * rng.standard_cauchy(N)
    if distribution == "gaussian":
        return rng.normal(loc=mean, scale=scale, size=N)
    if distribution == "uniform":
        return rng.uniform(low=mean - scale, high=mean + scale, size=N)
    raise ValueError(f"unknown distribution: {distribution!r}")


def critical_coupling_cauchy(scale):
    """Analytic critical coupling for Lorentzian (Cauchy) natural frequencies.

    For the Kuramoto model with i.i.d. frequencies drawn from a Lorentzian
    centered at the mean, g(omega) = gamma / (pi * ((omega - mean)^2 + gamma^2)),
    the onset of synchronization in the large-N limit occurs at K_c = 2 * gamma.

    This matches ``sample_frequencies(..., distribution="cauchy", scale=scale)``:
    we draw omega = mean + scale * X with X a standard Cauchy variable, which has
    density 1 / (pi * (1 + X^2)), so omega has half-width gamma = scale in the
    Lorentzian above.
    """
    return 2.0 * float(scale)


def critical_coupling_gaussian(scale):
    """Analytic critical coupling for Gaussian natural frequencies.

    For g(ω) = exp(-ω²/(2σ²))/(σ√(2π)) centered at 0, the Kuramoto onset
    K_c = 2/(π g(0)) = σ · √(8/π). This matches
    ``sample_frequencies(..., distribution="gaussian", scale=σ)``.
    """
    return float(scale) * float(np.sqrt(8.0 / np.pi))


@dataclass
class Simulation:
    t: np.ndarray          # shape (T,)
    theta: np.ndarray      # shape (T, N), phases mod 2*pi
    omega: np.ndarray      # shape (N,)
    K: float

    @property
    def r(self):
        r, _ = order_parameter(self.theta)
        return r

    @property
    def psi(self):
        _, psi = order_parameter(self.theta)
        return psi


def simulate(omega, K, theta0=None, t_end=50.0, n_steps=2000, rng=None, **kwargs):
    """Integrate the Kuramoto model.

    Parameters
    ----------
    omega : array, shape (N,)
        Natural frequencies.
    K : float
        Coupling strength.
    theta0 : array, shape (N,), optional
        Initial phases. Defaults to uniform on [0, 2*pi).
    t_end : float
    n_steps : int
        Number of evaluation points (uniform on [0, t_end]).
    rng : seed or Generator, optional
    **kwargs : passed through to scipy.integrate.solve_ivp.
    """
    omega = np.asarray(omega, dtype=float)
    N = omega.size

    if theta0 is None:
        rng = np.random.default_rng(rng)
        theta0 = rng.uniform(0.0, 2 * np.pi, size=N)
    theta0 = np.asarray(theta0, dtype=float)

    t_eval = np.linspace(0.0, t_end, n_steps)
    sol = solve_ivp(
        fun=lambda t, y: kuramoto_rhs(y, omega, K),
        t_span=(0.0, t_end),
        y0=theta0,
        t_eval=t_eval,
        method=kwargs.pop("method", "RK45"),
        rtol=kwargs.pop("rtol", 1e-6),
        atol=kwargs.pop("atol", 1e-9),
        **kwargs,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    theta = np.mod(sol.y.T, 2 * np.pi)  # shape (T, N)
    return Simulation(t=sol.t, theta=theta, omega=omega, K=float(K))


def sweep_K(K_values, N, t_end=50.0, n_steps=2000, transient_frac=0.5,
            distribution="cauchy", scale=1.0, rng=None):
    """Run a coupling sweep and return mean order parameter r per K.

    Uses one fixed draw of natural frequencies ``omega`` and one fixed initial
    phase vector ``theta0`` for every K so the sweep isolates coupling strength
    rather than resampling disorder each time. Each run still integrates from
    that same ``theta0`` at the given K (not the terminal state of the previous K).

    Averages r(t) over the second half of the run by default to discard
    transients, which is enough for the qualitative transition diagrams
    we expect to produce.
    """
    rng = np.random.default_rng(rng)
    omega = sample_frequencies(N, distribution=distribution, scale=scale, rng=rng)
    theta0 = rng.uniform(0.0, 2 * np.pi, size=N)

    r_mean = np.empty(len(K_values))
    for i, K in enumerate(K_values):
        sim = simulate(omega, K, theta0=theta0, t_end=t_end, n_steps=n_steps)
        cutoff = int(transient_frac * n_steps)
        r_mean[i] = sim.r[cutoff:].mean()
    return np.asarray(K_values, dtype=float), r_mean, omega


def sweep_K_multi_seed(
    K_values,
    N,
    n_seeds,
    *,
    base_seed=0,
    t_end=50.0,
    n_steps=2000,
    transient_frac=0.5,
    distribution="cauchy",
    scale=1.0,
):
    """Repeat ``sweep_K`` with independent disorder realizations (different rng seeds).

    Returns mean and population std (ddof=0) of ``r_mean`` curves across seeds.
    """
    if n_seeds < 1:
        raise ValueError("n_seeds must be >= 1")
    curves = []
    K_arr = None
    for s in range(n_seeds):
        K_arr, r_i, _ = sweep_K(
            K_values,
            N,
            t_end=t_end,
            n_steps=n_steps,
            transient_frac=transient_frac,
            distribution=distribution,
            scale=scale,
            rng=int(base_seed) + s,
        )
        curves.append(r_i)
    stack = np.stack(curves, axis=0)
    return K_arr, stack.mean(axis=0), stack.std(axis=0, ddof=0)
