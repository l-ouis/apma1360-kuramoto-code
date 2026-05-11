"""Kuramoto model utilities for APMA1360 simulations."""

from kuramoto_code.model import (
    Simulation,
    critical_coupling_cauchy,
    kuramoto_rhs,
    kuramoto_rhs_trajectory,
    order_parameter,
    sample_frequencies,
    simulate,
    sweep_K,
    sweep_K_multi_seed,
)
from kuramoto_code.theory import lorentzian_oa_steady_state_r

__all__ = [
    "Simulation",
    "critical_coupling_cauchy",
    "kuramoto_rhs",
    "kuramoto_rhs_trajectory",
    "lorentzian_oa_steady_state_r",
    "order_parameter",
    "sample_frequencies",
    "simulate",
    "sweep_K",
    "sweep_K_multi_seed",
]
