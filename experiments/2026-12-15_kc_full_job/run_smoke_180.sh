#!/bin/bash
# 180(2080 Ti,openmm_dev 本地副本,无 primary-context shim)冒烟:check 一次 + 四臂各一个 2000 步作业。openmm_dev 只读。
# 环境照 experiments/2026-12-09_kc_host_boundary/run_180.sh。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
OUT="$HERE/smoke180_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi14
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
COMMON=(--module "$ROOT/build/kc_module-abi14/libkernelcraft_module.so" --molink-build "$B/cuda"
        --calib-dir "$HERE/calib_cache" --steps "${STEPS:-2000}" --segment 500 --checkpoint-every 2)
"$ENV/bin/python" "$HERE/full_job.py" --mode check --out "$OUT/check" "${COMMON[@]}" > "$OUT/check.console" 2>&1 \
  || echo "check rc=$?" >> "$OUT/rc.txt"
for arm in base kcf kcu omm; do
  t0=$(date +%s.%N)
  "$ENV/bin/python" "$HERE/full_job.py" --mode job --arm $arm --out "$OUT/$arm" "${COMMON[@]}" > "$OUT/$arm.console" 2>&1 \
    || echo "$arm rc=$?" >> "$OUT/rc.txt"
  echo "$arm $(echo "$(date +%s.%N) - $t0" | bc)" >> "$OUT/process_wall.txt"
done
echo done > "$OUT/done.txt"
