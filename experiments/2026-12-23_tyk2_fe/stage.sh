#!/bin/bash
# 把这个作业用到的代码、插件、模型从 NFS 拷一次到本地盘,目录结构不变;生产环境不拷。可重跑
set -eo pipefail
S=${MOLINK_ROOT:-$HOME/molink}; D=$HOME/molink_rt/tyk2_fe/code; mkdir -p $D; cd $S
date +%T
E=experiments/2026-12-23_tyk2_fe; X=experiments/2026-12-22_tyk2_mlmm
for p in molink physics/hamiltonianir/src projects/openmm-kokkos/build/df-20261222r/cuda/plugins projects/openmm-kokkos/build/df-20261222r/cuda/python \
         projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so build/jax_mlp-20261222v/libmolink_jax_mlp.so build/edge_builder-20261222r/libmolink_edge_builder.so \
         $E/fe.py $E/models/solvent_mm.xml $E/models/solvent_region.json $E/out/equil_solvent.npz $E/models/solvent_cueq_sm_120 \
         $X/models/system_mm.xml $X/models/region.json $X/models/box.npy $X/out/equil_sm_120.npz $X/models/mace_regcueq_sm_120; do
  timeout 900 rsync -rtLR --exclude __pycache__ --exclude '*.pyc' $p $D/; echo "$(date +%T) $p"; done
du -sh $D; touch $D/READY; echo STAGED
