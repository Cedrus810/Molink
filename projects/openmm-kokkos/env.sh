# 施工环境口径(CONSTRUCTION_PLAN.md §0.3)。用法: source env.sh
# 注意: env 的 activate.d 钩子引用未设变量, 激活前不要开 set -u。
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
export OPENMM_DIR=/home/ruigengji/miniforge3/envs/openmm_dev
export PROJECT_ROOT=/home/ruigengji/molink/projects/openmm-kokkos
