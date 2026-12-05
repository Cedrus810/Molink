#!/usr/bin/env bash
# MACE-OFF24 medium 两臂(cueq / naive)OpenMM 端到端(kasuga01 2080 Ti;冒烟,不可续跑;环境只读使用)。
set -euo pipefail
ROOT=/home/ruigengji/molink
X=$ROOT/experiments/2026-12-03_mace_jax
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CPY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
PJRT=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
BUILD=$ROOT/experiments/2026-12-03_cueq_probe/b2_5/build
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
for arm in cueq naive; do
  M=$X/export_$arm; OUT=$X/run_$arm; mkdir -p "$OUT"
  { date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
  plans=(); [[ $arm == cueq ]] && plans=("$M/cueq_plans.txt")
  s=$(date +%s); "$BUILD/jaxc" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" "${plans[@]}" > "$M/jaxc.log" 2>&1
  echo "jaxc: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
  "$CPY" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_75'; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json"
  s=$(date +%s)
  PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" \
    MOLINK_JAX_PROBE_VERBOSE=1 LD_PRELOAD="$SHIM" "$ENV/bin/python" "$X/mace_gpu.py" "$M" "$BUILD/libmolink_jax_mlp.so" "$OUT/gpu.npz" \
    > "$OUT/gpu.txt" 2> "$OUT/gpu.err"
  echo "gpu: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
done
for arm in cueq naive; do
  JAX_PLATFORMS=cpu OMP_NUM_THREADS=16 "$CPY" "$X/mace_ref.py" "$X/off24m" "$X/run_$arm/gpu.npz" "$X/run_$arm/result.json" > "$X/run_$arm/ref.txt" 2> "$X/run_$arm/ref.err"
done
for arm in cueq naive; do echo "== $arm"; cat "$X/run_$arm/run.txt"; cat "$X/run_$arm/gpu.txt"; cat "$X/run_$arm/ref.txt"; done
