#!/bin/bash
# M-D 第一段第 3 步计时(用户 2026-11-20 "你跑起来"):md_perf.py。冒烟(180):ROUNDS=1 STEPS=200 WARMUP=50;正式(fulda 5090):默认。
# Python 用 /home/canna 的 openmm_dev(180 本地;fulda 经 NFS 挂载);插件 mb-20261120T163052;模块 kc_module-dev。
# 等 GPU 空闲(最多 30 分钟)。不可续跑(短)。输出 perf_runs/<host>_<stamp>/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052"
check_gpu_idle() {
    local p u
    p="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    u="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)"
    [[ -z "${p//[[:space:]]/}" && "${u//[[:space:]]/}" -le 5 ]]
}
OUT="$HERE/perf_runs/$(hostname)_$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
for i in $(seq 1 60); do check_gpu_idle && break; sleep 30; done
check_gpu_idle || { echo "ABORT: GPU busy for 30 min" >&2; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$B/cuda/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
"$ENV/bin/python" "$HERE/md_perf.py" --out "$OUT" --module "$ROOT/build/kc_module-dev/libkernelcraft_module.so" \
    --rounds "${ROUNDS:-10}" --steps "${STEPS:-2000}" --warmup "${WARMUP:-500}" > "$OUT/console.log" 2>&1
