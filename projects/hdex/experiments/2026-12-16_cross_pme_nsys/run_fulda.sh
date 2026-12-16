#!/usr/bin/env bash
# nsys kernel breakdown of the Cross-PME module on fulda (RTX 5090). User 2026-12-16: "开干".
set -eo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P=/home/ruigengji/molink/projects/hdex
ENV=/home/canna/miniforge3/envs/openmm_dev
L=/home/cyanus/hdex_nsys   # nsys report on the local disk, summary copied back
mkdir -p $L
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 OPENMM_PLUGIN_DIR=$ENV/lib/plugins PYTHONPATH=$P/src
export LD_LIBRARY_PATH=$ENV/lib
cd "$P"
echo "START $(date -Is)"
nsys profile --trace=cuda --capture-range=cudaProfilerApi --force-overwrite=true -o $L/dhfr_cross "$ENV/bin/python" "$D/prof.py"
nsys stats --report cuda_gpu_kern_sum --format csv -o $L/kern $L/dhfr_cross.nsys-rep
cp $L/kern_cuda_gpu_kern_sum.csv "$D/"
echo "END $(date -Is)"
echo "exit=0" > "$D/exit.txt"
