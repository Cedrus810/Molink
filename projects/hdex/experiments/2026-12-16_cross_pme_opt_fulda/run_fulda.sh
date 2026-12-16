#!/usr/bin/env bash
# Cross-PME timing on fulda (RTX 5090). User 2026-12-16: "开干" (after the kernel rework, single-precision FFT default). Env read-only: 180's openmm_dev copy mounted on fulda.
set -eo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P=/home/ruigengji/molink/projects/hdex
ENV=/home/canna/miniforge3/envs/openmm_dev
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export OPENMM_PLUGIN_DIR=$ENV/lib/plugins PYTHONPATH=$P/src
cd "$P"
{ date -Is; hostname; nvidia-smi --query-gpu=name,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$D/env.txt"
"$ENV/bin/python" "$D/timing.py"
echo "exit=$?" > "$D/exit.txt"
