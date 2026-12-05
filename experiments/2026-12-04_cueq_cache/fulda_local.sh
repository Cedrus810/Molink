#!/usr/bin/env bash
# fulda:cue 运行库与模型用本地盘副本(/home/cyanus/molink_rt,用户 2026-12-04 同意复制)+ U1D_ALGOS=4,
# 首个 Context 测 3 次 + cueq 臂正确性检查 1 次。等 GPU 上没有其他计算进程再开始(另一窗口的作业在跑时不抢)。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
F=$ROOT/experiments/2026-12-04_mace_fulda
L=/home/cyanus/molink_rt
R=$L/cueq-ops-0.10.0_cuda12.9
M=$L/models/mace_off24m_cueq_sm120
ENV=/home/canna/miniforge3/envs/openmm_dev
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
LIB=$F/build/libmolink_jax_mlp.so
OUT=$HERE/out_local; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
while true; do
  o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
  [[ -z "$o" ]] && break
  step "GPU busy, waiting: $o"; sleep 30
done
{ date -Is; uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; } >> "$OUT/run.txt"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
omm() { PYTHONPATH="$B/python:$ROOT:$F" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
        MOLINK_PJRT_PLUGIN="$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so" MOLINK_JAX_PROBE_VERBOSE=1 \
        LD_PRELOAD="$SHIM:$R/nvrtc/libnvrtc.so.12:$R/cublas/libcublasLt.so.12:$R/cublas/libcublas.so.12" "$@"; }
for i in 1 2 3; do
  step "time $i"
  omm timeout 900 "$ENV/bin/python" "$HERE/time_cueq.py" "$M" "$LIB" > "$OUT/time_$i.txt" 2> "$OUT/time_$i.err"
  step "time $i rc=$? $(cat "$OUT/time_$i.txt") | $(grep -c '\[cueq\] reuse  /home/cyanus' "$OUT/time_$i.err") local libs reused, $(grep -c '\[cueq\] loaded /home/cyanus' "$OUT/time_$i.err") local libs loaded"
done
step "check"
omm timeout 3600 "$ENV/bin/python" "$F/check_arm.py" cueq "$OUT/check_cueq_local.npz" "$M" "$LIB" > "$OUT/check.txt" 2> "$OUT/check.err"
step "check rc=$?"
step done
