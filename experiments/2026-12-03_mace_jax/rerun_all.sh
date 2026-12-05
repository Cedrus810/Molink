#!/usr/bin/env bash
# dtype 修正后完整重跑(kasuga01 2080 Ti;冒烟):导出两臂 -> OpenMM 端到端 + 参照 -> 交替计时 -> nsys(CUDA graph 节点级)。
set -euo pipefail
ROOT=/home/ruigengji/molink
X=$ROOT/experiments/2026-12-03_mace_jax
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
LIB=$ROOT/experiments/2026-12-03_cueq_probe/b2_5/build/libmolink_jax_mlp.so
cd "$X"
bash export.sh > export.log 2>&1
bash run.sh > run.log 2>&1
omm() { PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD=$SHIM "$@"; }
mkdir -p timing nsys
omm "$ENV/bin/python" mace_timing.py export_cueq export_naive "$LIB" timing/result.json 6 > timing/run.txt 2> timing/run.err
for arm in cueq naive; do
  omm nsys profile --trace=cuda --cuda-graph-trace=node --force-overwrite=true -o nsys/${arm}_node "$ENV/bin/python" nsys_run.py export_$arm "$LIB" > nsys/profile_$arm.log 2>&1
  nsys export --type sqlite --force-overwrite true -o nsys/${arm}_node.sqlite nsys/${arm}_node.nsys-rep > /dev/null 2>&1
done
echo done
