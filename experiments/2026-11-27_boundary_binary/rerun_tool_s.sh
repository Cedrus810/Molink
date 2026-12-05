#!/bin/bash
# run_b6.sh test 漏设 MOLINK_TOOL_S_CUDA_LIB：test_abi_module_cuda / test_molink_serialization_cuda 新旧构建各重跑一次（180）。
set -uo pipefail
ROOT=/home/ruigengji/molink; SNAP=$ROOT/projects/openmm-kokkos
OUT=$ROOT/experiments/2026-11-27_boundary_binary/runs/20261127T102558
export OPENMM_PLUGIN_DIR=/home/canna/miniforge3/envs/openmm_dev/lib/plugins MOLINK_TOOL_S_CUDA_LIB=$ROOT/build/tool_s/libmolink_tool_s_cuda.so
for pair in "old:$SNAP/build/async-20261124T204854" "new:$SNAP/build/b6-20261127T102558"; do
  pre=${pair%%:*}; b=${pair#*:}
  for t in test_abi_module_cuda test_molink_serialization_cuda; do
    rc=0; (cd $b/cuda && OPENMM_KOKKOS_PLUGIN_DIR=$b/cuda/plugins MOLINK_ABI_PROBE_LIB=$b/abi_probe/libmolink_abi_probe_cuda.so ./$t) > $OUT/${pre}_${t}_tools.txt 2>&1 || rc=$?
    echo "test exit=$rc" >> $OUT/${pre}_${t}_tools.txt
  done
done
for t in test_abi_module_cuda test_molink_serialization_cuda; do
  if diff <(grep -v -i -E 'µs|us/|ms|time|elapsed|took|build/|bytes' $OUT/old_${t}_tools.txt) <(grep -v -i -E 'µs|us/|ms|time|elapsed|took|build/|bytes' $OUT/new_${t}_tools.txt) > $OUT/diff_${t}_tools.txt; then echo "$t: same as old build"; else echo "$t: DIFFERS"; fi
done > $OUT/cpp_summary_tools.txt
