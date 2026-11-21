#!/bin/bash
# JAX_MLP_DESIGN.md 第 3 步：jax_dpa4 在 181（2080 Ti）上的冒烟（用户 2026-11-19："安排"）。
# 用法: run_181.sh <models_dir> <single|timing|nve> [test args...]
#   models_dir 下 water2 / cubic / triclinic（model.mlir、compile_options.pb、meta.json、cpu_ref_*.npz）；缺 model.pjrt 时先 jaxc 编译。
# primary-context shim 开（用户 2026-11-19 决定第 2 步起用 shim）。插件：build/np-20261110T155946（带邻居表，sm_75）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/np-20261110T155946/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT="$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so"
JAXC="$ROOT/experiments/2026-11-19_jax_probe_openmm/build/jaxc"
M="$(cd "$1" && pwd)"; CMD="$2"; shift 2
for d in "$M"/*/; do
  if [[ ! -f "$d/model.pjrt" || "$d/model.mlir" -nt "$d/model.pjrt" ]]; then
    s=$(date +%s); "$JAXC" "$PJRT" "$d/model.mlir" "$d/compile_options.pb" "$d/model.pjrt" > "$d/jaxc.log" 2>&1
    echo "jaxc $(basename "$d"): $(( $(date +%s) - s )) s, $(grep -o 'wrote.*' "$d/jaxc.log")"
  fi
done
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export MOLINK_JAX_DPA4_LIB="$HERE/build/libmolink_jax_dpa4.so" MOLINK_PJRT_PLUGIN="$PJRT"
export MOLINK_JAX_PROBE_VERBOSE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1
LD_PRELOAD="$SHIM" "$ENV/bin/python" "$ROOT/sdk/examples/jax_dpa4/test_jax_dpa4_openmm.py" "$CMD" --models "$M" "$@"
