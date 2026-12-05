#!/bin/bash
# 任务 6（fulda 5090）：jaxc 编 sm_120 .pjrt → 正确性 check → 计时（不压实 / 压实 / DeepmdForce）→ nsys（压实 / DeepmdForce）。
# 用户 2026-11-25："任务 6 现在跑起来告诉对面"。可重跑（已有 .pjrt 跳过 jaxc）。结束写 out/exit.txt。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev          # 180 的 openmm_dev 副本（fulda 挂载；只运行）
ENVD=/home/ruigengji/miniforge3/envs/openmm_dpa4c   # 生产，只运行
B="$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda"
BASE="$ROOT/experiments/2026-11-25_jaxmlp_base/build"
SHIM="$BASE/shim/libprimary_ctx_shim.so"
JAXC="$BASE/jax_probe/jaxc"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
PT2="$ROOT/experiments/2026-11-19_dpa4_fulda/frozen_dpa4_mini_graph_t2_sm120.pt2"
NSYS=/usr/local/bin/nsys
OUT="$HERE/out"; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"

for d in full c2; do
  m="$HERE/models/$d"
  if [[ ! -f "$m/model.pjrt" ]]; then
    s=$(date +%s); "$JAXC" "$PJRT" "$m/model.mlir" "$m/compile_options.pb" "$m/model.pjrt" > "$m/jaxc.log" 2>&1
    step "jaxc $d rc=$? $(( $(date +%s) - s )) s"
  fi
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" "$m/meta.json" "$ARCH"
done

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
jaxpy() { PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
          MOLINK_JAX_MLP_LIB="$BASE/libmolink_jax_mlp.so" MOLINK_PJRT_PLUGIN="$PJRT" LD_PRELOAD="$SHIM" "$@"; }
dppy()  { PYTHONPATH=/home/ruigengji/OpenMMML-DPA4C/build/python LD_PRELOAD="$SHIM" "$@"; }

step "check"
jaxpy timeout 1800 "$ENV/bin/python" "$HERE/bench.py" check "$HERE/models/full" "$HERE/models/c2" > "$OUT/check.txt" 2> "$OUT/check.err"; step "check rc=$?"

step "timing"
for r in 1 2; do   # 两遍交替，看前后漂移
  jaxpy timeout 1800 "$ENV/bin/python" "$HERE/bench.py" time jax "$HERE/models/full" >> "$OUT/time.txt" 2>> "$OUT/time.err"; step "time full rc=$?"
  jaxpy timeout 1800 "$ENV/bin/python" "$HERE/bench.py" time jax "$HERE/models/c2"   >> "$OUT/time.txt" 2>> "$OUT/time.err"; step "time c2 rc=$?"
  dppy  timeout 1800 "$ENVD/bin/python" "$HERE/bench.py" time deepmd "$PT2"           >> "$OUT/time.txt" 2>> "$OUT/time.err"; step "time deepmd rc=$?"
done

step "nsys"
NP=( profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true )
export NSTEPS=50
jaxpy timeout 1800 "$NSYS" "${NP[@]}" -o "$OUT/nsys_c2" "$ENV/bin/python" "$HERE/bench.py" nsys jax "$HERE/models/c2" > "$OUT/nsys_c2.log" 2>&1; step "nsys c2 rc=$?"
dppy  timeout 1800 "$NSYS" "${NP[@]}" -o "$OUT/nsys_deepmd" "$ENVD/bin/python" "$HERE/bench.py" nsys deepmd "$PT2" > "$OUT/nsys_deepmd.log" 2>&1; step "nsys deepmd rc=$?"
for n in c2 deepmd; do
  "$NSYS" stats -f csv --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum -o "$OUT/stats_$n" "$OUT/nsys_$n.nsys-rep" > "$OUT/stats_$n.log" 2>&1
  step "stats $n rc=$?"
done
step "done"
