#!/usr/bin/env bash
# B2-5 第 2–4 步(kasuga01 2080 Ti;冒烟,不可续跑):正式 jaxc 编 cueq 模型、补写 arch、OpenMM 进程(openmm_dev,shim 开)
# 经 JaxForce 算单点与 500 步闭环、openmm_dev_cueq CPU 参照判。环境都只读使用。
set -euo pipefail
ROOT=/home/ruigengji/molink
EXP=$ROOT/experiments/2026-12-03_cueq_probe
D=$EXP/b2_5
M=$D/model
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CPY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OUT=$D/run; mkdir -p "$OUT"
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
s=$(date +%s); "$D/build/jaxc" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" "$M/cueq_plans.txt" > "$M/jaxc.log" 2>&1
echo "jaxc: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
"$CPY" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json" "$ARCH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
s=$(date +%s)
PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" \
  MOLINK_JAX_PROBE_VERBOSE=1 LD_PRELOAD="$SHIM" "$ENV/bin/python" "$EXP/cueq_gpu.py" "$M" "$D/build/libmolink_jax_mlp.so" "$OUT/gpu.npz" \
  > "$OUT/gpu.txt" 2> "$OUT/gpu.err"
echo "gpu: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT:$EXP" "$CPY" "$EXP/cueq_ref.py" "$OUT/gpu.npz" "$D/probe.json" "$OUT/result.json" "$D/spread/ommlibs.json" "$D/spread/piplibs.json" > "$OUT/ref.txt" 2> "$OUT/ref.err"
cat "$OUT/run.txt" "$OUT/ref.txt"
