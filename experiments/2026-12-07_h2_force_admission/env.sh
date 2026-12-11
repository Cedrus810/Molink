# kasuga01 2080 Ti 的 OpenMM + jax_mlp 运行环境（同 experiments/2026-12-03_cueq_probe/b2_5/run_final.sh；环境只读使用）
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
export PYTHONPATH="$B/python:$ROOT:$ROOT/physics/hamiltonianir/src" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" \
  OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so" \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=$ENV/bin/python
