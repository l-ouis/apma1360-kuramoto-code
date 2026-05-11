import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kuramoto import sample_frequencies, simulate
from plotting import plot_order_parameter, plot_phase_evolution, plot_phases_on_circle


N = 200
K = 12.0
T_END = 40.0
SEED = 0

rng = np.random.default_rng(SEED)
omega = sample_frequencies(N, distribution="cauchy", scale=1.0, rng=rng)
sim = simulate(omega, K, t_end=T_END, n_steps=2000, rng=rng)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
plot_phases_on_circle(sim.theta[0], ax=axes[0, 0])
axes[0, 0].set_title(f"t = {sim.t[0]:.1f}, r = {sim.r[0]:.3f}")
plot_phases_on_circle(sim.theta[-1], ax=axes[0, 1])
axes[0, 1].set_title(f"t = {sim.t[-1]:.1f}, r = {sim.r[-1]:.3f}")
plot_order_parameter(sim, ax=axes[1, 0])
plot_phase_evolution(sim, ax=axes[1, 1])
fig.tight_layout()
plt.show()
