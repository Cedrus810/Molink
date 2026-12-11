#!/usr/bin/env bash
# fulda 5090:pair_radial="index" 对 off 的计时与正确性(2026-12-07)。可续跑:已有输出的步骤跳过。结束写 out_fulda/exit.txt。
# index 与 off 的 cue plan 结构不同,不能同进程(B2-5 handle 检查),所以每个进程只装一臂,off / index 进程交替各 3 次;
# 每个进程照 A4 协议:预热 500 步,10 轮 × 2000 步 Verlet 0.5 fs NVE(CUDA mixed)。
# off 用 fulda 本地盘的 12-04 导出物;index 模型放本目录 fulda_models/index,cue 运行库指向本地盘副本。环境只读使用。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
F=$ROOT/experiments/2026-12-04_mace_fulda
L=/home/cyanus/molink_rt
R=$L/cueq-ops-0.10.0_cuda12.9
OFF=$L/models/mace_off24m_cueq_sm120
IDX=$HERE/fulda_models/index
ENV=/home/canna/miniforge3/envs/openmm_dev
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
LIB=$F/build/libmolink_jax_mlp.so
PJRT=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OUT=$HERE/out_fulda; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
while true; do  # 别的窗口的作业在跑时不抢
  o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
  [[ -z "$o" ]] && break
  step "GPU busy, waiting: $o"; sleep 30
done
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } >> "$OUT/run.txt"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
omm() { PYTHONPATH="$B/python:$ROOT:$F" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
        MOLINK_PJRT_PLUGIN="$PJRT" LD_PRELOAD="$SHIM:$R/nvrtc/libnvrtc.so.12:$R/cublas/libcublasLt.so.12:$R/cublas/libcublas.so.12" "$@"; }
if [[ ! -f "$IDX/model.pjrt" ]]; then
  step "jaxc index"
  omm "$F/build/jaxc" "$PJRT" "$IDX/model.mlir" "$IDX/compile_options.pb" "$IDX/model.pjrt" "$IDX/cueq_plans.txt" > "$IDX/jaxc.log" 2>&1
  rc=$?; step "jaxc index rc=$rc"; [[ $rc -eq 0 ]] || exit $rc
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_120'; json.dump(m, open(p,'w'), indent=1)" "$IDX/meta.json"
fi
if [[ ! -f "$OUT/check_index.npz" ]]; then
  step "check index"
  MOLINK_JAX_PROBE_VERBOSE=1 omm timeout 3600 "$ENV/bin/python" "$F/check_arm.py" cueq "$OUT/check_index.npz" "$IDX" "$LIB" \
    > "$OUT/check_index.txt" 2> "$OUT/check_index.err"
  step "check index rc=$?"
fi
for rep in 1 2 3; do
  for arm in off index; do
    [[ -f "$OUT/perf_${arm}_$rep.json" ]] && continue
    m=$OFF; [[ $arm == index ]] && m=$IDX
    step "perf $arm $rep"
    omm timeout 1800 "$ENV/bin/python" "$F/perf_mace.py" "$m" "$m" "$LIB" "$OUT/perf_${arm}_$rep.json" cueq \
      > "$OUT/perf_${arm}_$rep.txt" 2> "$OUT/perf_${arm}_$rep.err"
    step "perf $arm $rep rc=$? $(tail -n 1 "$OUT/perf_${arm}_$rep.txt")"
  done
done
step done
