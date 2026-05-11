"""Closed-form limits used to compare simulations to analytics."""

from __future__ import annotations

import numpy as np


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
