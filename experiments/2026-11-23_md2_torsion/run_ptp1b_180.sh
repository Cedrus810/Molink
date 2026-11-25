#!/bin/bash
# M-D 第二段示范(180,2080 Ti):PTP1B C2 的 20 个二面角 / cos / sin CV,KERNELCRAFT vs OpenMM 原生 vs ost_geom_bias。冒烟级,不可续跑。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/ptp1b_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi12
export OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  echo "OM_ES_MOLINK_MODULES=${OM_ES_MOLINK_MODULES:-<unset: openmm-ES build/molink>}";
  ls -l "${OM_ES_MOLINK_MODULES:-/home/ruigengji/openmm-ES/build/molink}/libost_geom_bias.so"; } > "$OUT/run.txt"
"$ENV/bin/python" "$HERE/ptp1b_c2.py" --out "$OUT" --module "$ROOT/build/kc_module-abi12/libkernelcraft_module.so" \
    --calib-dir "$HERE/calib_cache" --rounds "${ROUNDS:-10}" --steps "${STEPS:-2000}" > "$OUT/console.log" 2>&1
