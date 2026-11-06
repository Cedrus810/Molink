#!/bin/bash
# Smoke of perf_overview.py (1 round x 200 steps): end to end once, measure build / step time for the formal plan.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261103T181727
set +u; source /home/ruigengji/molink/projects/openmm-kokkos/env.sh; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$B/cuda/python:/home/ruigengji/openmm-ES/src"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins"
export MOLINK_ABI_MODULE_LIB=/home/ruigengji/openmm-ES/experiments/2026-11-03_molink_abi_align/libost_torsion_umbrella.so
export MOLINK_ABI_PROBE_LIB="$B/abi_probe/libmolink_abi_probe_cuda.so"
OUT="$HERE/smoke_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader;
  ls -l --time-style=full-iso "$MOLINK_ABI_MODULE_LIB" /home/ruigengji/openmm-ES/src/om_sampling/runtime/openmm_torchforce.py; } > "$OUT/run.txt"
python "$HERE/perf_overview.py" --out "$OUT" --rounds 1 --steps 200 --warmup 100 --reps 5 > "$OUT/console.log" 2>&1
