#!/usr/bin/env bash
# Regenerate all PNGs under figures/ (same defaults as committed outputs).
# Run from repo root: ./scripts/regenerate_figures.sh
# Requires: pip install -e ".[dev]" (or pip install -e .) from this directory.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.mpl_cache}"
mkdir -p "$MPLCONFIGDIR" "$ROOT/figures"
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY="python"
"$PY" experiments/01_basic_sync.py --verbose
"$PY" experiments/03_phase_portrait.py --verbose
"$PY" experiments/02_coupling_sweep.py --verbose
"$PY" experiments/04_K_circle_grid.py --verbose
"$PY" experiments/05_n2_bifurcation.py --verbose
echo "Done. Outputs: $ROOT/figures/01_basic_sync.png $ROOT/figures/02_coupling_sweep.png $ROOT/figures/03_phase_portrait.png $ROOT/figures/04_K_circle_grid.png $ROOT/figures/05_n2_bifurcation.png $ROOT/figures/06_universal_scaling.png $ROOT/figures/07_firefly_lorentzian.png"
