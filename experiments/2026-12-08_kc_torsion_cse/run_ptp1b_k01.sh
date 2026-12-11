#!/bin/bash
# torsion CSE lowering(ABI 13)在真实宿主上的冒烟(kasuga01 2080 Ti;openmm_dev 只读;不可续跑):
# PTP1B C2 的 20 个二面角 / cos / sin CV,kcf(共享)/ kcb(batch)/ kcu(不融合)/ omm(原生)/ ost_geom_bias。
# 照 experiments/2026-11-23_md2_torsion/run_ptp1b_180.sh,换 ABI 13 的库与模块;轮数、步数缩小(冒烟级计时)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/ptp1b_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi13
export OM_ES_MOLINK_BUILD="$B/cuda" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
"$ENV/bin/python" "$HERE/ptp1b_c2_cse.py" --out "$OUT" --module "$ROOT/build/kc_module-abi13/libkernelcraft_module.so" \
    --calib-dir "$HERE/calib_cache" --rounds "${ROUNDS:-4}" --steps "${STEPS:-500}" --warmup 200 > "$OUT/console.log" 2>&1
