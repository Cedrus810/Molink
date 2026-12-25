#!/bin/zsh
#PBS -q default
#PBS -l select=1:ncpus=20:ngpus=1:mem=118gb:host=host-c
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -N molink_4080s
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=$HOME/modulefiles:$MODULEPATH

export MAMBA_EXE=$HOME/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=$HOME/miniforge3
source $HOME/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev

cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-25_yayoi42
export OMP_NUM_THREADS=20 MKL_NUM_THREADS=20
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# P20 正式测速:整组重复 3 遍
if bash ../2026-12-24_mts_run/compile.sh sm_89; then
  for k in 1 2 3; do echo "=== $(date +%T) mts $k"; bash run.sh mts out/mts_$k.txt || echo "mts $k rc=$?"; cat out/mts_$k.txt; done
fi
# P22 jax 在 GPU 上的速度
echo "=== $(date +%T) hessian"
bash run.sh compile_region && bash run.sh hessian; echo "hessian rc=$?"
tail -n 40 out/hessian_check.txt out/hessian_freq.txt
echo "=== done $(date '+%F %T') ==="
