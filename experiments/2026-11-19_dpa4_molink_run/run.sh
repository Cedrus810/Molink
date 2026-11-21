#!/bin/bash
# `molink run` 跑 DPA4（DeepmdForce，openmm_force）：一次 400 步，另一目录 200 + 续到 400（181，2080 Ti，几分钟）。可重跑（先清输出目录）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="/home/ruigengji/molink:$HERE:/home/ruigengji/OpenMMML-DPA4C/build/python"
export OMP_NUM_THREADS=4
PY=/home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python
M=/home/ruigengji/molink/molink/forces/manifests/dpa4_deepmd.yaml
I="${INSTANCE:-$HERE/instance_sm75.json}"
rm -rf "$HERE/out_once" "$HERE/out_split"
run() { "$PY" -m molink.cli run --manifest "$M" --instance "$I" --driver water306_driver:build "$@"; }
run --total-steps 400 --out "$HERE/out_once" > "$HERE/once.log" 2>&1; echo "once rc=$?"
run --total-steps 200 --out "$HERE/out_split" > "$HERE/split1.log" 2>&1; echo "split1 rc=$?"
run --total-steps 400 --out "$HERE/out_split" --resume > "$HERE/split2.log" 2>&1; echo "split2 rc=$?"
