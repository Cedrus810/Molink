#!/bin/bash
# 等 GPU 上没有计算进程、且 DPA4 计时写完 done,再跑 MACE cueq。
cd ${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_virial
until [[ $(tail -n 1 out/fulda_dpa4.txt) == done && -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 5; done
exec bash run_fulda.sh mace_cueq
