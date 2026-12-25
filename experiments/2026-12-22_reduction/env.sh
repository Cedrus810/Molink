# source env.sh <插件 tag> <edge_builder tag>:180 / host-b。环境变量 PLUGIN_TAG 覆盖插件 tag,JAX_MLP_TAG 覆盖 jax_mlp 的 tag,EDGE_BUILDER_TAG 覆盖 edge_builder 的 tag(调用它的脚本里写死了 tag 时用)
S=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_substrate; source ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_abi_v1/env_180.sh "${PLUGIN_TAG:-$1}" 20261222v; unset JAX_PLATFORMS
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *2080* ]] || export MOLINK_PJRT_PLUGIN=$HOME/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export MOLINK_JAX_MLP_LIB=$ROOT/build/jax_mlp-${JAX_MLP_TAG:-20261222v}/libmolink_jax_mlp.so MOLINK_EDGE_BUILDER_LIB=$ROOT/build/edge_builder-${EDGE_BUILDER_TAG:-$2}/libmolink_edge_builder.so
export PROBE_DIR=$ROOT/build/abi_v1_probe-20261222v1 MOLINK_KC_MODULE="$ROOT/build/kc_module-20261222j/libkernelcraft_module.so" KERNELCRAFT_LIB_DIR="$ROOT/build/kernelcraft-20261222j" KERNELCRAFT_CALIB_DIR="$S/calib"
export MOLINK_COMPOSE_CACHE_DIR=$ROOT/experiments/2026-12-22_reduction/out/cache; cd $ROOT/experiments/2026-12-22_reduction
