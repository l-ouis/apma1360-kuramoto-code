"""core code

The classical Kuramoto model for N coupled phase oscillators is

    $$ \frac{d \theta_i}{d t} = \omega_i + \frac{K}{N} * \sum_j \sin(\theta_j - \theta_i) $$ 

which, using the order parameter

    $$ r  e^{i \psi} = \frac{1}{N} * \sum_j \exp(i \theta_j) $$

gives

    $$ \frac{d \theta_i}{d t} = \omega_i + K  r  \sin(\psi - \theta_i) $$

"""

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
    """Right-hand side of the mean-field Kuramoto ODE."""
    r, psi = order_parameter(theta)
    return omega + K * r * np.sin(psi - theta)


def sample_frequencies(N, distribution="cauchy", scale=1.0, mean=0.0, rng=None):
    """Draw N natural frequencies from the requested distribution.

    Cauchy is the standard analytic choice (Kuramoto's original solution);
    Gaussian and uniform are common alternatives in the literature.
    """
    rng = np.random.default_rng(rng)
    if distribution == "cauchy":
        return mean + scale * rng.standard_cauchy(N)
    if distribution == "gaussian":
        return rng.normal(loc=mean, scale=scale, size=N)
    if distribution == "uniform":
        return rng.uniform(low=mean - scale, high=mean + scale, size=N)
    raise ValueError(f"unknown distribution: {distribution!r}")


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
