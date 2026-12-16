#!/bin/zsh
# PBS 模板。只改标了 ← 的几处，其余不动。来源：/home/ruigengji/E3D/learn_thermal.zsh 头部（跑通过）。
# 不加 set -u（mamba activate 遇到未定义变量会退出）；不夹带冒烟/测试步骤。
# 提交：qsub job.zsh
# #PBS 行末尾不能带注释（qsub 报 directive error，2026-10-23 实测），要改的项说明写在上一行：
# ← -q：walltime > 72h 改成 week
#PBS -q default
# ← select：yayoi09，用户给 16 核空闲、gpu1、50 GB → mem 40 GB
#PBS -l select=1:ncpus=16:ngpus=1:mem=40gb:host=yayoi09
# ← walltime：8 个运行同卡并发，串行合计约 4.7 h（4080S 实测），留余量
#PBS -l walltime=12:00:00
#PBS -j oe
# ← -N：作业名
#PBS -N hdex_seeds
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=/home/ruigengji/modulefiles:$MODULEPATH

export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev                                  # ← 环境名

cd /home/ruigengji/molink/projects/hdex                    # ← 项目目录
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2                 # ← 等于 ncpus
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python    # ← 和环境名一起改
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ← 运行命令：多种子独立重复（用户 2026-12-16 确认）：普通 MD 4 条（种子 21–24），秩 1 HREX 2 次（31、32），Cross-PME HREX 2 次（41、42）；
# 8 个进程同一张卡并发（ala2 小，单进程占不满 GPU），每个 2 线程；HREX 的 KS 对照复用 run1 的 MD
E=experiments/2026-12-16_m4; O=$E/run_seeds; mkdir -p $O
export PYTHONPATH=src:/home/ruigengji/molink
for s in 21 22 23 24; do MD_SEED=$s $P -u $E/physical_state_check.py $O/md_s$s 10000 500 md > $O/md_s$s.log 2>&1 & done
for s in 31 32; do HREX_SEED=$s $P -u $E/physical_state_check.py $O/rank1_s$s 10000 500 plain $E/run1/md/traj.dcd > $O/rank1_s$s.log 2>&1 & done
for s in 41 42; do HREX_SEED=$s $P -u $E/physical_state_check.py $O/cross_s$s 10000 500 cross $E/run1/md/traj.dcd > $O/cross_s$s.log 2>&1 & done
wait
grep -H "Error\|Traceback" $O/*.log; ls $O/*/compare.json
echo "=== done $(date '+%F %T') ==="
