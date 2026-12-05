#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ruigengji/molink
EXP="$ROOT/experiments/2026-12-03_cueq_probe"
PY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python

cd "$ROOT"
mkdir -p "$EXP/run180_a" "$EXP/run180_b"

JAX_PLATFORMS=cuda "$PY" "$EXP/b2_0_probe.py" \
  --out "$EXP/run180_a" --capacity 15837 2>&1 | tee "$EXP/run180_a/run.log"

JAX_PLATFORMS=cuda "$PY" "$EXP/b2_0_probe.py" \
  --out "$EXP/run180_b" --capacity 15837 2>&1 | tee "$EXP/run180_b/run.log"

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -o "$EXP/cueq_replay_180" "$EXP/cueq_replay.c" -ldl

"$EXP/cueq_replay_180" "$EXP/run180_a/plans.txt" 2>&1 | tee "$EXP/run180_a/replay.log"
"$EXP/cueq_replay_180" "$EXP/run180_b/plans.txt" 2>&1 | tee "$EXP/run180_b/replay.log"
