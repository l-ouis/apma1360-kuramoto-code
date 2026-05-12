"""Closed-form limits used to compare simulations to analytics."""

from __future__ import annotations

import numpy as np


def n2_fixed_points(K, delta_omega):
    """Phase-difference fixed points φ* of the N=2 Kuramoto model.

    With ω_1, ω_2 and Δω = ω_2 - ω_1, the phase difference φ = θ_2 - θ_1 obeys
    dφ/dt = Δω - K sin(φ). Fixed points exist iff K ≥ K_c = |Δω|, where the
    two branches collide in a saddle-node bifurcation:

        φ_stable   = arcsin(Δω/K)        ∈ [-π/2, π/2]
        φ_unstable = π - arcsin(Δω/K)    ∈ [π/2, 3π/2]

    Returns
    -------
    phi_stable, phi_unstable : ndarray
        Same shape as K; NaN where K < K_c.
    K_c : float
        Critical coupling |Δω|.
    """
    K = np.asarray(K, dtype=float)
    K_c = abs(float(delta_omega))
    phi_stable = np.full_like(K, np.nan, dtype=float)
    phi_unstable = np.full_like(K, np.nan, dtype=float)
    locked = (K >= K_c) & (K > 0)
    ratio = np.clip(float(delta_omega) / np.where(locked, K, 1.0), -1.0, 1.0)
    phi_stable[locked] = np.arcsin(ratio[locked])
    phi_unstable[locked] = np.pi - np.arcsin(ratio[locked])
    return phi_stable, phi_unstable, K_c


def n2_drift_frequency(K, delta_omega):
    """Time-averaged ⟨dφ/dt⟩ for the N=2 Kuramoto model below lock-in.

    For K < |Δω| the oscillators slip; integrating dφ/dt = Δω - K sin(φ)
    over one period gives ⟨φ̇⟩ = sign(Δω) · √(Δω² - K²). For K ≥ |Δω|
    the phases lock and ⟨φ̇⟩ = 0. The square-root singularity at K_c is
    the classic saddle-node "bottleneck" slowdown.
    """
    K = np.asarray(K, dtype=float)
    delta_omega = float(delta_omega)
    out = np.zeros_like(K, dtype=float)
    diff = delta_omega * delta_omega - K * K
    drifting = diff > 0.0
    out[drifting] = np.sign(delta_omega) * np.sqrt(diff[drifting])
    return out


def lorentzian_oa_steady_state_r(K, gamma):
    """Ott–Antonsen steady-state order parameter for Lorentzian (Cauchy) frequencies.

    For the all-to-all Kuramoto model with frequency density
    g(ω) = γ / (π (ω² + γ²)) (centered at 0), the critical coupling is K_c = 2γ.
    On the OA manifold the stable incoherent→partially coherent transition gives,
    for K > K_c, the steady modulus

        r = sqrt(1 - K_c / K) = sqrt(1 - 2γ / K).

    This matches our ``sample_frequencies(..., distribution="cauchy", scale=gamma)``
    convention (same γ as in ``critical_coupling_cauchy``). The Lorentzian onset
    K_c = 2γ and OA reductions are standard in Strogatz (2000) and Acebrón et al.
    (2005); see Rev. Mod. Phys. 77, 137–185.

    Parameters
    ----------
    K : float or array
        Coupling strength(s).
    gamma : float
        Lorentzian half-width (Cauchy scale in the sampler).

    Returns
    -------
    r : ndarray
        Same shape as ``K``; 0 where K <= K_c.
    """
    K_c = 2.0 * float(gamma)
    K = np.asarray(K, dtype=float)
    r = np.zeros_like(K, dtype=float)
    ok = K > K_c
    r[ok] = np.sqrt(np.clip(1.0 - K_c / K[ok], 0.0, 1.0))
    return r
