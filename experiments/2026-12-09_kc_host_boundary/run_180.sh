#!/bin/bash
# 180(2080 Ti,openmm_dev 本地副本,不用 primary-context shim)冒烟,openmm_dev 只读,不可续跑:ABI 14 模块的三斜盒 / 正交盒 / 设备错误,ABI 13 模块做对照。
# 环境照 experiments/2026-11-23_md2_torsion/run_ptp1b_180.sh(无 LD_PRELOAD)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/s180_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi14
export OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
NEW=$ROOT/build/kc_module-abi14/libkernelcraft_module.so
OLD=$ROOT/build/kc_module-abi13/libkernelcraft_module.so
py() { "$ENV/bin/python" "$HERE/module_check.py" --out "$OUT" "$@" >> "$OUT/console.log" 2>&1 || echo "rc=$? for $*" >> "$OUT/console.log"; }
py --case tri    --module "$NEW" --tag abi14
py --case tri    --module "$OLD" --tag abi13
py --case rect   --module "$NEW" --tag abi14
py --case rect   --module "$OLD" --tag abi13
py --case deverr --module "$NEW" --tag abi14
py --case deverr --module "$OLD" --tag abi13
echo "$OUT"
