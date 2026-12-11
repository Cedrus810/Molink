#!/usr/bin/env bash
# pair_radial 冒烟(kasuga01 2080 Ti;环境只读使用;不可续跑,重跑覆盖):
#   导出 concat / index 两个变体(cueq,FP32,uniform_1d,容量同 2026-12-03_mace_jax/export.sh)
#   -> jaxc -> OpenMM 端到端 7 帧 + FP64 参照判定(mace_gpu.py / mace_ref.py 原样)
#   -> 与 2026-12-03 的 export_cueq(pair_radial 关)同进程交替计时。
set -euo pipefail
ROOT=/home/ruigengji/molink
X=$ROOT/experiments/2026-12-03_mace_jax
H=$ROOT/experiments/2026-12-07_mace_pair_radial
P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CPY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
PJRT=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
BUILD=$ROOT/experiments/2026-12-03_cueq_probe/b2_5/build
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4  # 项目 CLAUDE.md:运行 cuEquivariance 模型必设
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$ROOT"
omm() { PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN="$PJRT" LD_PRELOAD="$SHIM" "$@"; }
for v in concat index; do
  M=$H/export_$v; OUT=$H/run_$v; mkdir -p "$OUT"
  echo "{\"dir\": \"$X/off24m\", \"dtype\": \"float32\", \"conv\": \"uniform_1d\", \"sc\": \"uniform_1d\", \"pair_radial\": \"$v\"}" > "$H/mace_$v.json"
  { date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
  s=$(date +%s)
  PYTHONPATH=$ROOT:$X "$CPY" -m molink.jaxmlp.export --model mace_cueq:load --model-config "$H/mace_$v.json" --cfg $P/cfg.npz \
    --case cubic --capacity 46665 --pair-capacity 15837 --custom-call-lib cueq --out "$M" > "$OUT/export.log" 2>&1
  echo "export: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
  s=$(date +%s); "$BUILD/jaxc" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" "$M/cueq_plans.txt" > "$M/jaxc.log" 2>&1
  echo "jaxc: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
  "$CPY" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_75'; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json"
  s=$(date +%s)
  MOLINK_JAX_PROBE_VERBOSE=1 omm "$ENV/bin/python" "$X/mace_gpu.py" "$M" "$BUILD/libmolink_jax_mlp.so" "$OUT/gpu.npz" > "$OUT/gpu.txt" 2> "$OUT/gpu.err"
  echo "gpu: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
done
for v in concat index; do
  JAX_PLATFORMS=cpu OMP_NUM_THREADS=16 "$CPY" "$X/mace_ref.py" "$X/off24m" "$H/run_$v/gpu.npz" "$H/run_$v/result.json" > "$H/run_$v/ref.txt" 2> "$H/run_$v/ref.err" &
done
mkdir -p "$H/timing"
omm "$ENV/bin/python" "$H/timing_n.py" "$BUILD/libmolink_jax_mlp.so" "$H/timing/result.json" 9 \
  off=$X/export_cueq concat=$H/export_concat index=$H/export_index > "$H/timing/run.txt" 2> "$H/timing/run.err"
wait
for v in concat index; do echo "== $v"; cat "$H/run_$v/run.txt" "$H/run_$v/gpu.txt" "$H/run_$v/ref.txt"; done
echo "== timing"; tail -n 1 "$H/timing/run.txt"
