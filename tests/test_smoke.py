import numpy as np
import pytest

from kuramoto_code.model import (
    critical_coupling_cauchy,
    kuramoto_rhs_trajectory,
    order_parameter,
    simulate,
    sweep_K,
    sweep_K_multi_seed,
)
from kuramoto_code.theory import lorentzian_oa_steady_state_r


def test_critical_coupling_cauchy():
    assert critical_coupling_cauchy(1.0) == pytest.approx(2.0)
    assert critical_coupling_cauchy(0.5) == pytest.approx(1.0)


def test_order_parameter_bounds():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, size=50)
    r, psi = order_parameter(theta)
    assert 0 <= r <= 1
    assert -np.pi <= psi <= np.pi


def test_simulate_short_run():
    rng = np.random.default_rng(1)
    omega = rng.normal(size=16)
    sim = simulate(omega, K=1.0, t_end=2.0, n_steps=41, rng=2)
    assert sim.theta.shape == (41, 16)
    assert np.all(sim.r >= -1e-9) and np.all(sim.r <= 1.0 + 1e-9)


def test_sweep_K_shapes():
    Ks = np.linspace(0.5, 1.5, 4)
    K_arr, r_mean, omega = sweep_K(Ks, N=24, t_end=3.0, n_steps=61, rng=0)
    assert K_arr.shape == (4,)
    assert r_mean.shape == (4,)
    assert omega.shape == (24,)


def test_sweep_K_multi_seed():
    Ks = np.linspace(0.5, 1.5, 3)
    K_arr, mean, std = sweep_K_multi_seed(
        Ks, N=20, n_seeds=2, base_seed=3, t_end=2.0, n_steps=51
    )
    assert K_arr.shape == (3,)
    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert np.all(std >= 0)


def test_kuramoto_rhs_trajectory_matches_rhs():
    rng = np.random.default_rng(4)
    theta = rng.uniform(0, 2 * np.pi, size=(10, 12))
    omega = rng.normal(size=12)
    K = 1.3
    from kuramoto_code.model import kuramoto_rhs

    vec = kuramoto_rhs_trajectory(theta, omega, K)
    for t in range(10):
        np.testing.assert_allclose(vec[t], kuramoto_rhs(theta[t], omega, K), rtol=0, atol=1e-12)


def test_lorentzian_oa_steady_state_r():
    gamma = 1.0
    K_c = 2 * gamma
    assert lorentzian_oa_steady_state_r(K_c * 0.5, gamma) == pytest.approx(0.0)
    K = np.array([K_c * 0.9, K_c * 1.1, 10.0])
    r = lorentzian_oa_steady_state_r(K, gamma)
    assert r[0] == pytest.approx(0.0)
    assert r[1] > 0
    assert r[2] == pytest.approx(np.sqrt(1.0 - K_c / 10.0))
