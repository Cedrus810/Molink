#!/bin/bash
# DPA4 在 fulda（RTX 5090，sm_120）上：jax_dpa4（MOLINK，JAX+PJRT）、DeepmdForce（OpenMMML-DPA4C，.pt2）、两者同一进程。
# 用户 2026-11-19："直接 fulda跑"。顺序执行，日志在本目录；可重跑（已有 .pjrt / .pt2 跳过对应编译 / 冻结）。
#  1. jaxc：models/{water2,cubic,triclinic}/model.mlir -> sm_120 的 model.pjrt
#  2. jax_dpa4 单点（phaseA 五构型 + cubic double）与计时（shim 开）。MOLINK 插件 np-20261110T155946 只有 sm_75 + PTX，在 5090 上现场 JIT
#  3. 冻结 sm_120 的 .pt2 2 档（DP_TRITON_INFER=2 DP_TF32_INFER=0 dp convert-backend；编译缓存放 fulda 本地盘）
#  4. DeepmdForce 对照：单点 + 计时（shim 关 / 开）
#  5. coexist.py：同一进程同一 Context（shim 开 / 关）
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
ENVD=/home/ruigengji/miniforge3/envs/openmm_dpa4c
B="$ROOT/projects/openmm-kokkos/build/np-20261110T155946/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT="$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so"
JAXC="$ROOT/experiments/2026-11-19_jax_probe_fulda/build/jaxc"
CK=/home/ruigengji/MLP/DPA4/DPA4-OMol/DPA4-Mini-OMol25-100M-v20260820.pt
PT2="$HERE/frozen_dpa4_mini_graph_t2_sm120.pt2"
MODELS="$HERE/${MODELS:-models_hp}"   # models_hp = 导出时 matmul 精度 highest（第一轮 models/ 是 DEFAULT，5090 上走 TF32）
step() { echo "[$(date -Is)] $*" >> "$HERE/run.txt"; }
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$HERE/run.txt"

step "1 jaxc"
for d in "$MODELS"/*/; do
  [[ -f "$d/model.pjrt" ]] && continue
  s=$(date +%s); "$JAXC" "$PJRT" "$d/model.mlir" "$d/compile_options.pb" "$d/model.pjrt" > "$d/jaxc.log" 2>&1
  step "jaxc $(basename "$d") rc=$? $(( $(date +%s) - s )) s"
done

export OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins"
export MOLINK_JAX_DPA4_LIB="$HERE/build/libmolink_jax_dpa4.so" MOLINK_PJRT_PLUGIN="$PJRT"
export MOLINK_JAX_PROBE_VERBOSE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1
T="$ROOT/sdk/examples/jax_dpa4/test_jax_dpa4_openmm.py"

step "2 jax_dpa4 single / timing (shim)"
TAG="$(basename "$MODELS")"
PYTHONPATH="$B/python" LD_PRELOAD="$SHIM" timeout 1800 "$ENV/bin/python" "$T" single --models "$MODELS" > "$HERE/jax_single_$TAG.log" 2>&1; step "single rc=$?"
PYTHONPATH="$B/python" LD_PRELOAD="$SHIM" timeout 1800 "$ENV/bin/python" "$T" timing --models "$MODELS" --steps 200 > "$HERE/jax_timing_$TAG.log" 2>&1; step "timing rc=$?"

step "3 freeze sm_120 .pt2 (DP_TRITON_INFER=2)"
if [[ ! -f "$PT2" ]]; then
  mkdir -p "$HERE/tmp_freeze" /home/cyanus/inductor_cache/dpa4
  # Triton 在 sm_120 上找 ptxas-blackwell；不激活环境时 CONDA_PREFIX 为空，它的退路找不到 env 里的 ptxas（CUDA 12.9，支持 sm_120）
  ( cd "$HERE/tmp_freeze" && export TORCHINDUCTOR_CACHE_DIR=/home/cyanus/inductor_cache/dpa4 DP_TF32_INFER=0 PYTHONDONTWRITEBYTECODE=1 \
      TRITON_PTXAS_BLACKWELL_PATH="$ENVD/bin/ptxas" &&
    s=$(date +%s) && DP_TRITON_INFER=2 timeout 5400 "$ENVD/bin/dp" convert-backend "$CK" "$PT2" && echo "freeze wall $(( $(date +%s) - s )) s" ) \
    > "$HERE/freeze_t2.log" 2>&1
  step "freeze rc=$?"
fi

step "4 DeepmdForce control"
if [[ -f "$PT2" ]]; then
  for mode in noshim shim; do
    pre=""; [[ $mode == shim ]] && pre="$SHIM"
    PYTHONPATH=/home/ruigengji/OpenMMML-DPA4C/build/python LD_PRELOAD="$pre" timeout 1800 "$ENVD/bin/python" \
      "$ROOT/experiments/2026-11-19_dpa4_openmm/control_deepmdforce.py" --model "$PT2" --steps 200 > "$HERE/control_$mode.log" 2>&1
    step "control $mode rc=$?"
  done

  step "5 coexist"
  for mode in shim noshim; do
    pre=""; [[ $mode == shim ]] && pre="$SHIM"
    PYTHONPATH="/home/ruigengji/OpenMMML-DPA4C/build/python:$B/python" COEXIST_PT2="$PT2" COEXIST_JAXM="$MODELS/cubic" \
      LD_PRELOAD="$pre" timeout 1800 "$ENVD/bin/python" "$ROOT/experiments/2026-11-19_dpa4_molink_coexist/coexist.py" \
      > "$HERE/coexist_$mode.log" 2>&1
    step "coexist $mode rc=$?"
  done
fi
step "done"
