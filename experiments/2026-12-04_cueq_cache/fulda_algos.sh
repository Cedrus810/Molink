#!/usr/bin/env bash
# fulda 5090:CUEQUIVARIANCE_OPS_U1D_ALGOS 各取值的首个 Context 耗时与稳态 ms/步;选稳态最快的取值重跑 cueq 臂正确性检查。
# 用户 2026-12-04:"好了我们可以继续往下干了是吧"。可续跑(已有输出跳过)。结束写 out_fulda/exit.txt。环境只读使用。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
F=$ROOT/experiments/2026-12-04_mace_fulda
ENV=/home/canna/miniforge3/envs/openmm_dev
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
LIB=$F/build/libmolink_jax_mlp.so
OUT=$HERE/out_fulda; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } >> "$OUT/run.txt"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
omm() { PYTHONPATH="$B/python:$ROOT:$F" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
        MOLINK_PJRT_PLUGIN="$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so" LD_PRELOAD="$SHIM" "$@"; }
for v in default 0 1 2 3 4 5; do
  [[ -s "$OUT/time_$v.txt" ]] && continue
  extra=(); [[ $v != default ]] && extra=(CUEQUIVARIANCE_OPS_U1D_ALGOS=$v)
  step "time $v"
  omm env "${extra[@]}" timeout 900 "$ENV/bin/python" "$HERE/time_cueq.py" "$F/models/cueq" "$LIB" > "$OUT/time_$v.txt" 2> "$OUT/time_$v.err"
  step "time $v rc=$? $(cat "$OUT/time_$v.txt")"
done
best=$(for v in 0 1 2 3 4 5; do m=$(grep -o 'median [0-9.]*' "$OUT/time_$v.txt" | cut -d' ' -f2); [[ -n "$m" ]] && echo "$m $v"; done | sort -n | head -1 | cut -d' ' -f2)
step "best U1D_ALGOS=$best"
echo "$best" > "$OUT/best.txt"
if [[ -n "$best" && ! -f "$OUT/check_cueq_algos$best.npz" ]]; then
  step "check cueq ALGOS=$best"
  omm env CUEQUIVARIANCE_OPS_U1D_ALGOS=$best MOLINK_JAX_PROBE_VERBOSE=1 timeout 3600 "$ENV/bin/python" "$F/check_arm.py" cueq \
    "$OUT/check_cueq_algos$best.npz" "$F/models/cueq" "$LIB" > "$OUT/check_cueq_algos$best.txt" 2> "$OUT/check_cueq_algos$best.err"
  step "check rc=$?"
fi
step done
