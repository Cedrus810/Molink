#!/bin/zsh
# PBS 模板。只改标了 ← 的几处，其余不动。来源：/home/ruigengji/E3D/learn_thermal.zsh 头部（跑通过）。
# 不加 set -u（mamba activate 遇到未定义变量会退出）；不夹带冒烟/测试步骤。
# 提交：qsub job.zsh
# #PBS 行末尾不能带注释（qsub 报 directive error，2026-10-23 实测），要改的项说明写在上一行：
# ← -q：walltime > 72h 改成 week
#PBS -q default
# ← select：yayoi31，32 核 / 1 GPU / 64 GB − 10 GB
#PBS -l select=1:ncpus=32:ngpus=1:mem=54gb:host=yayoi31
# ← walltime：估 40–60 min，留余量
#PBS -l walltime=12:00:00
#PBS -j oe
# ← -N：作业名
#PBS -N hdex_cross
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=/home/ruigengji/modulefiles:$MODULEPATH

export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev                                  # ← 环境名

cd /home/ruigengji/molink/projects/hdex                    # ← 项目目录
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32               # ← 等于 ncpus
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python    # ← 和环境名一起改
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

E=experiments/2026-12-16_m4                                 # ← 运行命令（两步：Cross-PME HREX + 复用 run1 的 MD 对照，然后 FES / 占比 / bootstrap）
PYTHONPATH=src:/home/ruigengji/molink $P -u $E/physical_state_check.py $E/run_cross 10000 500 cross $E/run1/md/traj.dcd && \
PYTHONPATH=src:/home/ruigengji/molink $P -u $E/analyze_fes.py $E/run_cross $E/run1/md/traj.dcd
echo "=== done $(date '+%F %T') ==="
