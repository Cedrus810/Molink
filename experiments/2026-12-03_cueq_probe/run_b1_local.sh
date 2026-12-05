#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ruigengji/molink
EXP="$ROOT/experiments/2026-12-03_cueq_probe"
PY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python

cd "$ROOT"
mkdir -p "$EXP/run_b1_c15837" "$EXP/run_b1_c46665"

for capacity in 15837 46665; do
  out="$EXP/run_b1_c${capacity}"
  XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda "$PY" "$EXP/b1_probe.py" \
    --out "$out" --capacity "$capacity" --repeats 5 \
    2>&1 | tee "$out/run.log"
done
