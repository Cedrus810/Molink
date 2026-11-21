#!/bin/bash
# JAX_MLP_DESIGN.md §4.2 第 2 步在 fulda（RTX 5090，sm_120，驱动 615）上复跑（用户 2026-11-19："继续 fulda上跑吧"）。
# 1) jaxc 在本机 GPU 上把 model_n{64,3000}/model.mlir 编成 sm_120 的 model.pjrt
# 2) 验收脚本 shim 开 / 关各一次；插件用原生 sm_120 构建 build/arch-sm120-20261104（没重建）
# 几分钟；可重跑（覆盖 log 与 .pjrt）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/arch-sm120-20261104/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT="$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$HERE/run.txt"
for n in 64 3000; do
  "$HERE/build/jaxc" "$PJRT" "$HERE/model_n$n/model.mlir" "$HERE/model_n$n/compile_options.pb" "$HERE/model_n$n/model.pjrt" \
      > "$HERE/jaxc_n$n.log" 2>&1
done
export PYTHONPATH="$B/python"
export OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins"
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export MOLINK_JAX_PROBE_LIB="$HERE/build/libmolink_jax_probe.so"
export MOLINK_PJRT_PLUGIN="$PJRT"
export MOLINK_JAX_PROBE_VERBOSE=1 OPENMM_PRIMARY_CTX_SHIM_VERBOSE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TF_CPP_MIN_LOG_LEVEL=1
T="$ROOT/sdk/examples/jax_probe/test_jax_probe_openmm.py"
for mode in shim noshim; do
  rc=0
  if [[ $mode == shim ]]; then
    LD_PRELOAD="$SHIM" timeout 900 "$ENV/bin/python" "$T" "$HERE/model_n64" "$HERE/model_n3000" > "$HERE/$mode.log" 2>&1 || rc=$?
  else
    timeout 900 "$ENV/bin/python" "$T" "$HERE/model_n64" "$HERE/model_n3000" > "$HERE/$mode.log" 2>&1 || rc=$?
  fi
  echo "exit=$rc" >> "$HERE/$mode.log"
  echo "$mode exit=$rc"
done
date -Is >> "$HERE/run.txt"
