# 180 / host-a 通用:source env_180.sh <插件 stamp> <tag>
ROOT=${MOLINK_ROOT:-$HOME/molink}; S="$1"; T="$2"
ENV=$HOME/miniforge3/envs/openmm_dev; [[ -x $ENV/bin/python ]] || ENV=$HOME/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-$S"
export PYTHONPATH="$B/cuda/python:$ROOT:$ROOT/physics/hamiltonianir/src" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
  MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so \
  PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PROBE_DIR="$ROOT/build/abi_v1_probe-$T" \
  JAX_LIB="$ROOT/build/jax_mlp-$T/libmolink_jax_mlp.so" EB_LIB="$ROOT/build/edge_builder-$T/libmolink_edge_builder.so" \
  OLD_JAX_LIB="$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so" OLD_EB_LIB="$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
