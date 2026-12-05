#!/usr/bin/env bash
# 补测(kasuga01 2080 Ti;冒烟,不可续跑;用户 2026-12-03"剩下的可以测一测"):
#  1. 两边 nvrtc / cublasLt / cublas 版本(openmm_dev vs openmm_dev_cueq 的 pip wheel)-> libs/versions.txt
#  2. 同一进程两个不同 cueq 模型(model/ 与 model_c16000/)-> two_models/
#  3. LD_PRELOAD pip 的 nvrtc/cublas,让 OpenMM 与 cue 都用导出环境那一份,重跑单点 + 闭环 + 参照 -> run_piplibs/
set -euo pipefail
ROOT=/home/ruigengji/molink
EXP=$ROOT/experiments/2026-12-03_cueq_probe
D=$EXP/b2_5
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
CENV=/home/ruigengji/miniforge3/envs/openmm_dev_cueq
SP=$CENV/lib/python3.12/site-packages
CPY=$CENV/bin/python
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
PJRT=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
LIB=$D/build/libmolink_jax_mlp.so
PIP_LIBS="$SP/nvidia/cuda_nvrtc/lib/libnvrtc.so.12:$SP/nvidia/cublas/lib/libcublasLt.so.12:$SP/nvidia/cublas/lib/libcublas.so.12"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
omm() { PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" MOLINK_PJRT_PLUGIN="$PJRT" "$ENV/bin/python" "$@"; }
mkdir -p "$D/libs" "$D/two_models" "$D/run_piplibs"

# 1. 版本
: > "$D/libs/versions.txt"
for tag in openmm_dev pip; do
  if [[ $tag == openmm_dev ]]; then n=$ENV/lib/libnvrtc.so.12; l=$ENV/lib/libcublasLt.so.12; c=$ENV/lib/libcublas.so.12
  else n=$SP/nvidia/cuda_nvrtc/lib/libnvrtc.so.12; l=$SP/nvidia/cublas/lib/libcublasLt.so.12; c=$SP/nvidia/cublas/lib/libcublas.so.12; fi
  python3 -c "
import ctypes, os, sys
tag, nvrtc, lt, cublas = sys.argv[1:5]
for p in (nvrtc, lt, cublas): print(f'{tag} file {os.path.realpath(p)}')
n = ctypes.CDLL(nvrtc); a, b = ctypes.c_int(), ctypes.c_int(); n.nvrtcVersion(ctypes.byref(a), ctypes.byref(b)); print(f'{tag} nvrtcVersion {a.value}.{b.value}')
L = ctypes.CDLL(lt, mode=ctypes.RTLD_GLOBAL); L.cublasLtGetVersion.restype = ctypes.c_size_t; print(f'{tag} cublasLtGetVersion {L.cublasLtGetVersion()}')
C = ctypes.CDLL(cublas); v = [ctypes.c_int() for _ in range(3)]
[C.cublasGetProperty(k, ctypes.byref(v[k])) for k in range(3)]; print(f'{tag} cublasGetProperty {v[0].value}.{v[1].value}.{v[2].value}')
" $tag $n $l $c >> "$D/libs/versions.txt"
done
objdump -p "$SP/cuequivariance_ops/lib/libcue_ops.so" | grep -E 'NEEDED|SONAME' > "$D/libs/libcue_ops_dynamic.txt"

# 2. 两个不同模型
LD_PRELOAD="$SHIM" MOLINK_JAX_PROBE_VERBOSE=1 omm "$EXP/cueq_two_models.py" "$D/model" "$D/model_c16000" "$LIB" ab "$D/two_models/ab.json" \
  > "$D/two_models/ab.txt" 2> "$D/two_models/ab.err" || true
LD_PRELOAD="$SHIM" MOLINK_JAX_PROBE_VERBOSE=1 omm "$EXP/cueq_two_models.py" "$D/model" "$D/model_c16000" "$LIB" b "$D/two_models/b.json" \
  > "$D/two_models/b.txt" 2> "$D/two_models/b.err" || true

# 3. 全用 pip 库
LD_PRELOAD="$SHIM:$PIP_LIBS" MOLINK_JAX_PROBE_VERBOSE=1 omm "$EXP/cueq_gpu.py" "$D/model" "$LIB" "$D/run_piplibs/gpu.npz" \
  > "$D/run_piplibs/gpu.txt" 2> "$D/run_piplibs/gpu.err"
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT:$EXP" "$CPY" "$EXP/cueq_ref.py" "$D/run_piplibs/gpu.npz" "$D/probe.json" "$D/run_piplibs/result.json" "$D/spread/ommlibs.json" "$D/spread/piplibs.json" \
  > "$D/run_piplibs/ref.txt" 2> "$D/run_piplibs/ref.err"
cat "$D/libs/versions.txt"; cat "$D/two_models/ab.txt" "$D/two_models/b.txt"; grep -E 'reuse|loaded' "$D/run_piplibs/gpu.err" | sort | uniq -c; cat "$D/run_piplibs/ref.txt"
