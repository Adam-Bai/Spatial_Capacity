#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SPATIAL_ROOT:-/home/dell/jiaxing/bby/GSE213688}"
cd "$ROOT"
mkdir -p logs results/extended_ablation
REF="${E87_REFERENCE:-$ROOT/results/E87_full_model/20261206_151259}"
ALG="${SPATIAL_ALGORITHM:-$HERE/frozen_spatialcapacity.py}"
test -s "$REF/config.json"
test -s "$ALG"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u "$HERE/extended_ablation.py" --algorithm "$ALG" --reference "$REF" "$@" 2>&1 | tee "$ROOT/logs/extended_ablation_$(date +%Y%m%d_%H%M%S).log"
