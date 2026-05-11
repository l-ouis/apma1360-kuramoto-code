Project Proposal: Synchronization Phenomena:

Our group will investigate synchronization phenomena in dynamical systems and produce a
research report on how the theory of synchronization can be applied to real-world scenarios and
use cases. Through synchronization, large populations of independent oscillators, each with its
own natural rhythm, can spontaneously fall into step once their coupling exceeds a critical
value. This transition appears across biology, physics, engineering, and computing, which
makes it particularly applicable to many real-world settings.

We will focus on the Kuramoto model of coupled phase oscillators and examine how it captures
synchronization in real-world systems such as firing neurons, pacemaker cells in the heart, and
fireflies flashing in unison. Despite its simplicity, the Kuramoto model reproduces the behavior of
many of these phenomena, making it an ideal point of study between theory and application.

This project will extend course material by moving from the study of individual dynamics (many
of which have oscillatory behavior, like the bead-on-a-hoop) to the study of collective behavior of
many coupled dynamics. The shift from individual trajectory to population behavior extends the
study and analysis we’ve done so far in APMA1360.

On the analytical side, we will walk through the derivation of the Kuramoto model and draw out
several insights it provides, including the existence of solutions for partial and full
synchronization and the nature of the transition to synchrony. We will also discuss the key
modeling assumptions, such as weak coupling and phase dependence, and how these
assumptions affect real-world modeling considerations.

On the computational side, we will implement examples and visualizations in Python to produce
oscillation diagrams, phase-space plots, and numerical tests of our analytical predictions. By
sweeping parameters, we will observe synchronization transitions directly by sweeping
parameters. We may also simulate toy physical setups, like metronomes on a shared platform
or small networks of coupled oscillators.

## Running the code

**Python:** 3.10 or newer.

Install the package in editable mode from the repository root (needed so `import kuramoto_code` works without `PYTHONPATH` hacks):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                            # pinned deps + pytest (see pyproject.toml)
pytest -q                                          # smoke tests (~1–2s)
```

Alternative (same pins via `requirements*.txt`): `pip install -r requirements-dev.txt && pip install -e .`

### Figures (`figures/`)

The repository includes **committed PNGs** (`01_basic_sync.png`, `02_coupling_sweep.png`, `03_phase_portrait.png`) so clones have reference outputs. To **reproduce** them bit-for-bit with the same script defaults, use a headless backend and regenerate:

```bash
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl_cache}" && mkdir -p "$MPLCONFIGDIR"
./scripts/regenerate_figures.sh
```

Or run the steps yourself (order matches the script: **01**, **03**, then slow **02**):

```bash
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl_cache}" && mkdir -p "$MPLCONFIGDIR"
python experiments/01_basic_sync.py --verbose
python experiments/03_phase_portrait.py --verbose
python experiments/02_coupling_sweep.py --verbose   # ~5–10 min with defaults (400 osc., 14 K, 6 seeds, 4000 steps each)
```

**Note:** Exact PNG bytes can still differ slightly by OS/Matplotlib build; parameters and defaults are fixed in the experiment scripts. If `pip install` fails on pinned wheels, relax the `==` versions in `pyproject.toml` / `requirements.txt` together.

Useful flags (all experiments support `--output-dir`, `--dpi`; see `--help`):

- **01**: `--save` always writes PNG even on interactive backends; `--no-show` skips the GUI window.
- **02**: `--n-seeds 1` removes the shaded std band; `--no-theory` hides the OA curve; tune `--n`, `--n-k`, `--n-steps` for speed.
- **03**: `--k-factor`, `--indices`, `--subsample`.

Copy PNGs into a report or slides (example):

```bash
mkdir -p report/assets && cp figures/*.png report/assets/
```

Proposal mapping: **01** ≈ oscillation diagrams; **03** ≈ phase-space style; **02** ≈ parameter sweep + **K_c** + OA **r(K)** benchmark + variability across frequency draws.

### Alignment with key references

The implementation follows the **classical all-to-all Kuramoto model** and **mean-field order parameter** notation discussed by **Kuramoto (1975)**, **Strogatz (2000, *Physica D* 143, 1–20)**, and the comprehensive review by **Acebrón et al. (2005, *Rev. Mod. Phys.* 77, 137–185, doi:10.1103/RevModPhys.77.137)**: coupling **K/N** in the microscopic equations, **r e^{iψ} = N^{-1} Σ_j e^{iθ_j}**, and the equivalent **θ̇_i = ω_i + K r sin(ψ − θ_i)** form. For **Lorentzian (Cauchy) natural frequencies** with half-width **γ**, the code uses the standard critical coupling **K_c = 2γ** and compares simulations to the **infinite-N Lorentzian steady-state** **r = √(1 − K_c/K)** for **K > K_c** (Ott–Antonsen / Lorentzian reduction, as summarized in that literature).

**Wolchover (2019, *Quanta*)** surveys **broader** synchronization phenomena (e.g., exotic states and patterns beyond the basic transition). This repository **does not** simulate those extended setups; it targets the **baseline Kuramoto transition** and order parameter that underpin the story in Kuramoto / Strogatz / Acebrón.