#!/bin/bash
# module_graph 入口端到端(180,2080 Ti):① attach_check.py;② molink run 800 步连续 vs 400 步 + 续跑到 800 步。
# 冒烟,不可续跑。用法:run_e2e.sh <build stamp>
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/df-${1:?stamp}"
OUT="$HERE/runs/$1/e2e"; rm -rf "$OUT"; mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OPENMM_PLUGIN_DIR="$ENV/lib/plugins" OPENMM_KOKKOS_PLUGIN_DIR="$B/cuda/plugins" PYTHONPATH="$B/cuda/python:$ROOT:$HERE"
LIB="$B/dataflow_probe/libmolink_dataflow_probe_cuda.so"
cd "$HERE"
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
rc=0; "$ENV/bin/python" attach_check.py "$LIB" "$OUT/instance.json" > "$OUT/attach_check.txt" 2>&1 || rc=$?
echo "attach_check rc=$rc" >> "$OUT/attach_check.txt"
M=$ROOT/molink/forces/manifests/module_graph.yaml
run() { "$ENV/bin/python" -m molink.cli run --manifest "$M" --instance "$OUT/instance.json" --driver driver:build "$@"; }
run --out "$OUT/cont" --total-steps 800 > "$OUT/cont.log" 2>&1; echo "cont rc=$?" >> "$OUT/cont.log"
run --out "$OUT/split" --total-steps 400 > "$OUT/split1.log" 2>&1; echo "split1 rc=$?" >> "$OUT/split1.log"
run --out "$OUT/split" --total-steps 800 > "$OUT/split2.log" 2>&1; echo "split2 rc=$?" >> "$OUT/split2.log"
if cmp -s "$OUT/cont/energies.csv" "$OUT/split/energies.csv"; then echo "energies.csv identical" > "$OUT/compare.txt";
else echo "energies.csv DIFFER" > "$OUT/compare.txt"; fi
exit "$rc"
