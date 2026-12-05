#!/bin/bash
# A4 计时(fulda 5090;用户 2026-11-27 "跑一下"):jaxc 编 sm_120 的 pair_mlp → make_bias --total 导出 K=2/8/32
# (DHFR 的 K 定义)→ perf_a4.py(10 臂 × 10 轮 × 2000 步,预热 500)。可重跑:已有 .pjrt / bias.json 跳过;
# 计时每次写新目录 run_fulda/<时间戳>/。结束写 exit.txt。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev          # 180 的 openmm_dev 副本(fulda 挂载;只运行)
B="$ROOT/projects/openmm-kokkos/build/b6-20261127T102558/cuda"
JB="$ROOT/experiments/2026-11-25_jaxmlp_base/build"
SHIM="$JB/shim/libprimary_ctx_shim.so"
JAXC="$JB/jax_probe/jaxc"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
KCMOD="$ROOT/build/kc_module-abi12/libkernelcraft_module.so"
SRC="$ROOT/experiments/2026-11-25_jaxmlp_base/pair_cubic"
M="$HERE/models/pair_cubic_sm120"
OUT="$HERE/run_fulda/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$OUT" "$M"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"

if [[ ! -f "$M/model.pjrt" ]]; then
  cp "$SRC/model.mlir" "$SRC/compile_options.pb" "$SRC/meta.json" "$M/"
  s=$(date +%s); "$JAXC" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" > "$M/jaxc.log" 2>&1
  rc=$?; step "jaxc rc=$rc $(( $(date +%s) - s )) s"; [[ $rc -eq 0 ]] || exit 1
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json" "$ARCH"
fi

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
export KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-abi12"
for K in 2 8 32; do
  if [[ ! -f "$HERE/perf_K$K/bias.json" ]]; then
    s=$(date +%s); "$ENV/bin/python" "$HERE/make_bias.py" --out "$HERE/perf_K$K" --k $K --total > "$OUT/make_bias_K$K.out" 2>&1
    rc=$?; step "make_bias K=$K rc=$rc $(( $(date +%s) - s )) s"; [[ $rc -eq 0 ]] || exit 1
  fi
done

step "perf"
PYTHONPATH="$ROOT:$B/python:$HERE" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_JAX_MLP_LIB="$JB/libmolink_jax_mlp.so" MOLINK_PJRT_PLUGIN="$PJRT" LD_PRELOAD="$SHIM" \
  timeout 3600 "$ENV/bin/python" "$HERE/perf_a4.py" --out "$OUT" --biasdir "$HERE" --model-dir "$M" --kc-module "$KCMOD" ${PERF_ARGS:-} \
  > "$OUT/perf.out" 2>&1
rc=$?; step "perf rc=$rc"; exit $rc
