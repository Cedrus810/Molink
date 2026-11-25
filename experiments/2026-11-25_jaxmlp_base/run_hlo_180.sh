#!/bin/bash
# 任务 4(180):用带 HLO dump 的编译选项重编 new_cubic(不压实)与 new_cubic_c2(压实),只要优化后 HLO 文本;不改已有 model.pjrt。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OUT="$HERE/run_hlo_180"; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader; } > "$OUT/run.txt"
for c in c2 full; do
  d=$([[ $c == c2 ]] && echo new_cubic_c2 || echo new_cubic)
  rm -rf "$HERE/hlo_dump_$c"; mkdir -p "$HERE/hlo_dump_$c"
  s=$(date +%s); "$HERE/build/jax_probe/jaxc" "$PJRT" "$HERE/$d/model.mlir" "$HERE/hlo_$c.pb" "$OUT/$c.pjrt" > "$OUT/jaxc_$c.log" 2>&1
  echo "jaxc $c: $(( $(date +%s) - s )) s, $(ls "$HERE/hlo_dump_$c" | wc -l) dump files" >> "$OUT/run.txt"
done
