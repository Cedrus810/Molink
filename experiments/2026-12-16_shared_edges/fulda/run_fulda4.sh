#!/usr/bin/env bash
# fulda 5090:共享边 vs 各自挑边,四个模型对(pair_mlp 306 / 2448 原子、DPA4、MACE-OFF24m cueq)的正确性与冒烟计时(2026-12-16;
# 用户:"你做一下  fulda 空的就测";2026-12-16 补测 X2c(用户:"开干");边向量梯度路径 V1/V2/V2c(用户:"开干");DPA4 / MACE 的边向量梯度路径(用户:"开干 fulda 拿着"))。先等 GPU 上没有别的计算进程;已有输出的步骤跳过(可续跑)。结束写 out/exit.txt。
# 环境只读使用:Python 用 180 的 openmm_dev 副本(/home/canna,NFS 挂到 fulda);PJRT 与 cue 库同 MACE 路线 B 的 fulda 做法。
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
SP=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages
R=/home/cyanus/molink_rt/cueq-ops-0.10.0_cuda12.9
MACE_X=/home/cyanus/molink_rt/models/mace_off24m_cueq_sm120
B=$ROOT/projects/openmm-kokkos/build/df-20261216T152533/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
JAXC=$ROOT/experiments/2026-12-04_mace_fulda/build/jaxc
export JAX_LIB=$ROOT/build/jax_mlp-20261216df/libmolink_jax_mlp.so EB_LIB=$ROOT/build/edge_builder-20261216/libmolink_edge_builder.so
export MOLINK_PJRT_PLUGIN=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
M=$H/models; OUT=$H/out4; mkdir -p "$OUT"; rm -f "$OUT/exit.txt"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
step() { echo "[$(date -Is)] $*" >> "$OUT/run.txt"; }
while true; do  # 别的窗口的作业在跑时不抢
  o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
  [[ -z "$o" ]] && break
  step "GPU busy, waiting: $o"; sleep 30
done
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,compute_cap,utilization.gpu,memory.used --format=csv,noheader;
  md5sum "$H/../vcheck.py" "$H/fbench.py" "$JAX_LIB" "$EB_LIB"; ls -d "$MACE_X"; } >> "$OUT/run.txt"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
export CUEQUIVARIANCE_OPS_U1D_ALGOS=4   # 必设(用户 2026-12-04;experiments/2026-12-04_cueq_cache/RESULTS.md)
omm() { PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" \
        LD_PRELOAD="$SHIM:$R/nvrtc/libnvrtc.so.12:$R/cublas/libcublasLt.so.12:$R/cublas/libcublas.so.12" "$@"; }
for d in dpa4_v mace_v; do
  [[ -f "$M/$d/model.pjrt" ]] && continue
  plans=(); [[ -f "$M/$d/cueq_plans.txt" ]] && plans=("$M/$d/cueq_plans.txt")
  s=$(date +%s); omm "$JAXC" "$MOLINK_PJRT_PLUGIN" "$M/$d/model.mlir" "$M/$d/compile_options.pb" "$M/$d/model.pjrt" "${plans[@]}" \
    > "$M/$d/jaxc.log" 2>&1; rc=$?
  step "jaxc $d rc=$rc $(( $(date +%s) - s )) s"; [[ $rc -eq 0 ]] || exit $rc
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_120'; json.dump(m, open(p,'w'), indent=1)" "$M/$d/meta.json"
done
# 名字 X V 参照 E rcut 计时步数 Y(DPA4 / MACE 都是 cubic 306 原子,rcut 0.6)
CASES=("dpa4 $M/dpa4_x $M/dpa4_v $M/dpa4_x/cpu_ref_cubic.npz 15837 0.6 300 $M/dpa4_y"
       "mace $MACE_X $M/mace_v - 15837 0.6 1000 $M/mace_y")
for c in "${CASES[@]}"; do
  read -r name xd vd ref e rc steps yd <<< "$c"
  if [[ ! -f "$OUT/vcheck_$name.json" ]]; then
    JAX_PLATFORMS=cpu omm timeout 1800 "$ENV/bin/python" "$H/../vcheck.py" cubic "$xd" "$vd" "$ref" "$e" "$rc" "$OUT/vcheck_$name.json" \
      > "$OUT/vcheck_$name.txt" 2> "$OUT/vcheck_$name.err"
    step "vcheck $name rc=$?"
  fi
  if [[ ! -f "$OUT/bench_$name.json" ]]; then
    VDIR="$vd" omm timeout 3600 "$ENV/bin/python" "$H/fbench.py" cubic "$xd" "$yd" "$e" "$rc" "$steps" 5 "$OUT/bench_$name.json" X1,Y1,V1,X2,X2c,Y2,Y2c,V2,V2c \
      > "$OUT/bench_$name.txt" 2> "$OUT/bench_$name.err"
    step "bench $name rc=$?"
  fi
done
step done
