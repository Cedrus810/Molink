#!/bin/bash
# M-B 真实多模块冒烟(180,RTX 2080 Ti;Python 用 180 本地 openmm_dev 副本,只读使用)。正确性,不计时。不可续跑(短)。
# 插件 build/mb-20261120T163052;KERNELCRAFT 模块 build/kc_module-dev;ost_geom_bias 用 openmm-ES 默认 build/molink(0.8.10)。
# 输出 runs/<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
PY=$ENV/bin/python
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/runs/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  echo "python=$PY"; ls -l /home/ruigengji/openmm-ES/build/molink/libost_geom_bias.so; } > "$OUT/run.txt"
"$PY" "$HERE/mb_real.py" --out "$OUT" --kc-module "$ROOT/build/kc_module-dev/libkernelcraft_module.so" \
    > "$OUT/console.log" 2>&1
