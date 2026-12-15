#!/bin/bash
# kasuga01(2080 Ti)冒烟:本地 MetaD 作业三臂各 4000 步 + kct / omm 的"2000 步 checkpoint 再续跑到 4000 步"。openmm_dev 只读。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/metad_k01_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi15
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
COMMON=(--module "$ROOT/build/kc_module-abi15/libkernelcraft_module.so" --molink-build "$B/cuda" --steps ${STEPS:-4000})
for arm in base kct omm; do
  "$ENV/bin/python" "$HERE/metad_job.py" --arm $arm --out "$OUT/$arm" "${COMMON[@]}" > "$OUT/$arm.console" 2>&1 \
    || echo "$arm rc=$?" >> "$OUT/rc.txt"
done
for arm in kct omm; do
  "$ENV/bin/python" "$HERE/metad_job.py" --arm $arm --out "$OUT/${arm}_split" --resume-at 2000 --checkpoint-every 2 "${COMMON[@]}" \
    > "$OUT/${arm}_split.console" 2>&1 || echo "${arm}_split rc=$?" >> "$OUT/rc.txt"
done
echo "$OUT"
