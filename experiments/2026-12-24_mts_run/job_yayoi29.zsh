#!/bin/zsh
#PBS -q default
#PBS -l select=1:ncpus=32:ngpus=1:mem=54gb:host=host-d
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -N tyk2_mts_nve
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=$HOME/modulefiles:$MODULEPATH

export MAMBA_EXE=$HOME/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=$HOME/miniforge3
source $HOME/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev

cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-24_mts_run
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

O=out/nve_1ns_3090
bash compile.sh sm_86 && bash nve.sh run $O 0 1000 && bash nve.sh run $O 1 1000 && bash nve.sh show $O
echo "=== done rc=$? $(date '+%F %T') ==="
