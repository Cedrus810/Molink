#!/bin/bash
# 任务 1 第 8 步(180,2080 Ti;冒烟,不可续跑)。先 jaxc 编 old_* / new_* / spring 成 model.pjrt(本卡架构),
# 新导出的 meta 补写 arch;再跑 compare_modules.py(shim 开),再不开 shim 跑一次 dpa4 子集,对比结果、查 stderr 提示。
# Python 用 180 本地 openmm_dev 副本(只读);PJRT 插件用 NFS openmm_dev 的(只读,dlopen)。插件 build/mb-20261120T163052。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/home/ruigengji/molink
ENV=/home/canna/miniforge3/envs/openmm_dev
B="$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda"
SHIM="$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so"
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
JAXC="$HERE/build/jax_probe/jaxc"  # conda 编译器编(181 系统 gcc 编的那份在 180 上报 "CPU ISA level is lower than required")
OLD="$HERE/build/jax_dpa4/libmolink_jax_dpa4.so"  # 同一源码,conda 编译器重编(原 11-19 那份是 181 系统 gcc 16 编的)
NEW="$HERE/build/libmolink_jax_mlp.so"
OUT="$HERE/run_180"; mkdir -p "$OUT"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$OUT/exit.txt"' EXIT
{ date -Is; hostname; uptime; nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used --format=csv,noheader; } > "$OUT/run.txt"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
for d in old_water2 old_cubic new_water2 new_cubic spring; do
  [[ -f "$HERE/$d/model.pjrt" && "$HERE/$d/model.pjrt" -nt "$HERE/$d/model.mlir" ]] && continue  # 已编过(重跑不重编)
  s=$(date +%s); "$JAXC" "$PJRT" "$HERE/$d/model.mlir" "$HERE/$d/compile_options.pb" "$HERE/$d/model.pjrt" > "$HERE/$d/jaxc.log" 2>&1
  echo "jaxc $d: $(( $(date +%s) - s )) s" >> "$OUT/run.txt"
done
# 同一 MLIR 编两次,看可执行文件是否逐字相同(编译本身是否可复现)
[[ -f "$HERE/recompile_water2.pjrt" ]] || "$JAXC" "$PJRT" "$HERE/new_water2/model.mlir" "$HERE/new_water2/compile_options.pb" \
    "$HERE/recompile_water2.pjrt" > "$OUT/recompile.log" 2>&1
cmp -s "$HERE/recompile_water2.pjrt" "$HERE/new_water2/model.pjrt" && echo "recompile water2: identical" >> "$OUT/run.txt" \
    || echo "recompile water2: DIFFERS from the first compile of the same MLIR" >> "$OUT/run.txt"
for d in new_water2 new_cubic spring; do  # 新导出的 meta 补写架构(jaxc 不改,由这里写)
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']=sys.argv[2]; json.dump(m, open(p,'w'), indent=1)" \
      "$HERE/$d/meta.json" "$ARCH"
done
export PYTHONPATH="$B/python" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=1 PYTHONDONTWRITEBYTECODE=1
rc=0
RESULT_TAG=shim LD_PRELOAD="$SHIM" "$ENV/bin/python" "$HERE/compare_modules.py" "$HERE" "$OLD" "$NEW" all > "$OUT/compare_shim.txt" 2> "$OUT/compare_shim.err" || rc=1
RESULT_TAG=noshim "$ENV/bin/python" "$HERE/compare_modules.py" "$HERE" "$OLD" "$NEW" dpa4 > "$OUT/compare_noshim.txt" 2> "$OUT/compare_noshim.err" || rc=1
"$ENV/bin/python" - "$HERE" > "$OUT/shim_vs_noshim.txt" <<'PY'
import os, sys
import numpy as np
h = sys.argv[1]
a, b = np.load(os.path.join(h, "results_shim.npz")), np.load(os.path.join(h, "results_noshim.npz"))
for t in sorted({k.split("/")[0] for k in a.files}):  # 有 / 无 shim 都有末位级的运行间噪声,按噪声比
    de, df = abs(float(a[t + "/E"]) - float(b[t + "/E"])), float(np.abs(a[t + "/F"] - b[t + "/F"]).max())
    ne, nf = max(float(a[t + "/noiseE"]), float(b[t + "/noiseE"])), max(float(a[t + "/noiseF"]), float(b[t + "/noiseF"]))
    print(f"{t}: shim vs no shim |dE| {de:.3g} max|dF| {df:.3g} (noise {ne:.3g} / {nf:.3g}) -> "
          f"{'within 2x noise' if de <= 2 * ne and df <= 2 * nf else 'OUTSIDE'}")
err = open(os.path.join(h, "run_180", "compare_noshim.err")).read()
print("noshim stderr has 'shim not active':", "shim not active" in err)
PY
exit $rc
