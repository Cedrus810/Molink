#!/usr/bin/env bash
# smoke.sh 的计时补跑(2026-12-07):index 变体的 conv_tp plan 结构与 off 不同,同进程会被 handle 检查拒绝
# (B2-5 的设计,一个进程只装一种 plan 结构),所以分进程:[off+concat] [index] [off] 依次各 9 轮 × 100 步,重复 2 遍。
set -euo pipefail
ROOT=/home/ruigengji/molink
X=$ROOT/experiments/2026-12-03_mace_jax
H=$ROOT/experiments/2026-12-07_mace_pair_radial
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
LIB=$ROOT/experiments/2026-12-03_cueq_probe/b2_5/build/libmolink_jax_mlp.so
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
omm() { PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so LD_PRELOAD=$SHIM "$@"; }
cd "$H"; mkdir -p timing
for rep in 1 2; do
  omm "$ENV/bin/python" timing_n.py "$LIB" timing/off_concat_$rep.json 9 off=$X/export_cueq concat=$H/export_concat > timing/off_concat_$rep.txt 2> timing/off_concat_$rep.err
  omm "$ENV/bin/python" timing_n.py "$LIB" timing/index_$rep.json 9 index=$H/export_index > timing/index_$rep.txt 2> timing/index_$rep.err
  omm "$ENV/bin/python" timing_n.py "$LIB" timing/off_$rep.json 9 off=$X/export_cueq > timing/off_$rep.txt 2> timing/off_$rep.err
done
for f in timing/*_[12].txt; do echo "$f: $(tail -n 1 $f)"; done
