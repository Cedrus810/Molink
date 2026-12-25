#!/bin/bash
# 一次编齐 MOLINK 的二进制产物(2026-12-22,F1;docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.4 A)。
#   scripts/build_all.sh <tag> [plugin] [jax_mlp] [edge_builder] [buffer_stats] [kernelcraft] [kc_module]     缺省全部
#   ARCHS="75 86 89 120"  KERNELCRAFT 库的架构(每个架构一份);JOBS=8 每个目标的并行数
# 都编到新目录 build/<名字>-<tag>(插件:projects/openmm-kokkos/build/df-<tag>),已存在就报错退出,不覆盖旧构建。
# 一律用 conda 的 g++ 作宿主编译器(避免系统 g++ 的产物带 AVX-512 导致其他机器无法运行)。只用 CPU。
# 结束后把产物记进 build/build_manifest.json(molink doctor 用它核对)。日志在 build/logs-<tag>/。
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:?用法: build_all.sh <tag> [目标...]}"; shift
WHAT=("$@"); [[ ${#WHAT[@]} -gt 0 ]] || WHAT=(plugin jax_mlp edge_builder buffer_stats kernelcraft kc_module)
ARCHS="${ARCHS:-75 86 89 120}"; JOBS="${JOBS:-8}"
source "$ROOT/projects/openmm-kokkos/env.sh"
CXX="$OPENMM_DIR/bin/x86_64-conda-linux-gnu-c++"; NVCC="$OPENMM_DIR/bin/nvcc"; PY="$OPENMM_DIR/bin/python"
SNAP="$ROOT/projects/openmm-kokkos"; L="$ROOT/build/logs-$TAG"; mkdir -p "$L"
cm() {  # 日志名 源目录 构建目录 [cmake 选项...]
  local n="$1" s="$2" b="$3"; shift 3
  { cmake -S "$s" -B "$b" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" \
      -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="$CXX" "$@" && cmake --build "$b" --parallel "$JOBS"; } > "$L/$n.log" 2>&1
}
declare -A DIR=([plugin]="$SNAP/build/df-$TAG" [jax_mlp]="$ROOT/build/jax_mlp-$TAG" [edge_builder]="$ROOT/build/edge_builder-$TAG"
                [buffer_stats]="$ROOT/build/buffer_stats-$TAG"
                [kernelcraft]="$ROOT/build/kernelcraft-$TAG" [kc_module]="$ROOT/build/kc_module-$TAG")
for w in "${WHAT[@]}"; do
  [[ -n "${DIR[$w]}" ]] || { echo "没有目标 $w(有:${!DIR[*]})" >&2; exit 2; }
  [[ ! -e "${DIR[$w]}" ]] || { echo "${DIR[$w]} 已存在,换一个 tag" >&2; exit 2; }
done
build() {
  case "$1" in
    plugin) cm plugin "$SNAP/cuda-plugin" "${DIR[plugin]}/cuda" -DOPENMM_DIR="$OPENMM_DIR" -DMOLINK_PYTHON=ON \
              -DKOKKOS_CUDA_DIR="$SNAP/third_party/kokkos-install-cuda-sm75" -DMOLINK_TOOL_S_CUDA_LIB="$ROOT/build/tool_s/libmolink_tool_s_cuda.so";;
    jax_mlp) CXX="$CXX" bash "$ROOT/sdk/modules/jax_mlp/build.sh" "${DIR[jax_mlp]}" > "$L/jax_mlp.log" 2>&1;;
    edge_builder) cm edge_builder "$ROOT/sdk/modules/edge_builder" "${DIR[edge_builder]}";;
    buffer_stats) cm buffer_stats "$ROOT/sdk/modules/buffer_stats" "${DIR[buffer_stats]}";;
    kc_module) cm kc_module "$ROOT/compiler/kernelcraft/molink_module" "${DIR[kc_module]}";;
    kernelcraft) for a in $ARCHS; do cm "kernelcraft_sm_$a" "$ROOT/compiler/kernelcraft" "${DIR[kernelcraft]}/sm_$a" \
                   -DCMAKE_CUDA_ARCHITECTURES="$a-real" -DKC_ARCH="$a" || return 1; done;;
  esac
}
rc=0; libs=()
for w in "${WHAT[@]}"; do  # 逐个编,每个用 JOBS 个核
  if build "$w"; then echo "ok   $w  ${DIR[$w]}"; else echo "FAIL $w  见 $L/" >&2; rc=1; continue; fi
  while IFS= read -r f; do libs+=("$f"); done < <(find "${DIR[$w]}" -maxdepth 3 -name '*.so' \( -path '*/plugins/*' -o -name 'libmolink_*' -o -name 'libkernelcraft_*' \) -not -path '*/CMakeFiles/*')
done
[[ ${#libs[@]} -eq 0 ]] || PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 "$PY" -m molink.cli doctor --record "$ROOT/build/build_manifest.json" "${libs[@]}"
exit $rc
