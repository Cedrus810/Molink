#!/usr/bin/env bash
# MACE-OFF24 medium 三臂(cueq / naive / torch;torch_cueq 因 180 副本环境无 cuequivariance_torch 而不跑)fulda 5090:jaxc sm_120 → 单臂正确性数据 → A4 计时 → nsys(cueq、naive)。
# 用户 2026-12-04:"可以 fulda启动"。可续跑:已有输出的步骤跳过。结束写 out/exit.txt。环境只读使用。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev          # 180 的 openmm_dev 副本(fulda 挂载;只运行)
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages   # 生产,只读:PJRT 插件与 cue 库
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
BUILD=$HERE/build   # conda 编译器编(kasuga01 系统 g++ 产物要求 x86-64-v4,fulda 的 285K 不支持)
LIB=$BUILD/libmolink_jax_mlp.so
PJRT=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
NSYS=/usr/local/bin/nsys
OUT="$HERE/out"; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,driver_version,utilization.gpu,memory.used --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } >> "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
# 2026-12-04 15:30 后加入(用户:"写脚本但是务必文档提示之后所有人";experiments/2026-12-04_cueq_cache/RESULTS.md)。
# out/ 里 12-04 上午的结果是不设时跑的;out_failed_*/ 同。
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4
omm() { PYTHONPATH="$B/python:$ROOT:$HERE" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
        MOLINK_PJRT_PLUGIN="$PJRT" LD_PRELOAD="$SHIM" "$@"; }

for a in cueq naive; do
  m="$HERE/models/$a"
  if [[ ! -f "$m/model.pjrt" ]]; then
    plans=(); [[ $a == cueq ]] && plans=("$m/cueq_plans.txt")
    s=$(date +%s); "$BUILD/jaxc" "$PJRT" "$m/model.mlir" "$m/compile_options.pb" "$m/model.pjrt" "${plans[@]}" > "$m/jaxc.log" 2>&1
    step "jaxc $a rc=$? $(( $(date +%s) - s )) s"
  fi
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" "$m/meta.json" "$ARCH"
done

if [[ ! -f "$OUT/smoke.json" ]]; then  # 三臂同进程冒烟(1 轮 × 20 步,预热 10);不过就停
  step "smoke"
  omm timeout 1800 "$ENV/bin/python" "$HERE/perf_mace.py" "$HERE/models/cueq" "$HERE/models/naive" "$LIB" "$OUT/smoke.json" \
    cueq,naive,torch 1 20 10 > "$OUT/smoke.txt" 2> "$OUT/smoke.err"
  rc=$?; step "smoke rc=$rc"; [[ $rc -eq 0 ]] || exit $rc
fi

for a in cueq naive torch; do
  if [[ ! -f "$OUT/check_$a.npz" ]]; then
    step "check $a"
    extra=(); [[ $a != torch* ]] && extra=("$HERE/models/$a" "$LIB")
    MOLINK_JAX_PROBE_VERBOSE=1 omm timeout 3600 "$ENV/bin/python" "$HERE/check_arm.py" $a "$OUT/check_$a.npz" "${extra[@]}" \
      > "$OUT/check_$a.txt" 2> "$OUT/check_$a.err"
    step "check $a rc=$?"
  fi
done

if [[ ! -f "$OUT/perf.json" ]]; then
  step "perf"
  omm timeout 7200 "$ENV/bin/python" "$HERE/perf_mace.py" "$HERE/models/cueq" "$HERE/models/naive" "$LIB" "$OUT/perf.json" \
    cueq,naive,torch > "$OUT/perf.txt" 2> "$OUT/perf.err"
  step "perf rc=$?"
fi

for a in cueq naive; do
  if [[ ! -f "$OUT/nsys_$a.nsys-rep" ]]; then
    step "nsys $a"
    omm timeout 1800 "$NSYS" profile --trace=cuda --cuda-graph-trace=node --force-overwrite=true -o "$OUT/nsys_$a" \
      "$ENV/bin/python" "$ROOT/experiments/2026-12-03_mace_jax/nsys_run.py" "$HERE/models/$a" "$LIB" > "$OUT/nsys_$a.log" 2>&1
    step "nsys $a rc=$?"
  fi
done
step "done"
