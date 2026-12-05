#!/usr/bin/env bash
# cue NVRTC 缓存与并行编译对 plan 回放耗时的影响(无 Python 的 C 回放程序,MACE-OFF24 的 8 个 plan)。
# 用法:cache_test.sh <tag>   (kasuga01 或 fulda;缓存目录 nvrtc_cache_<tag>/)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG=${1:?tag}
R=$HERE/../2026-12-03_cueq_probe/cueq_replay
[[ -n "${REPLAY:-}" ]] && R=$REPLAY
P=$HERE/mace_plans_b20.txt
C=$HERE/nvrtc_cache_$TAG
OUT=$HERE/out_$TAG; mkdir -p "$OUT"
rm -rf "$C"; mkdir -p "$C"
run() { local name=$1; shift; local s=$(date +%s.%N); env "$@" "$R" "$P" > "$OUT/$name.log" 2>&1; local rc=$?;
        printf "%-22s rc=%d wall=%.1f s  replay_sum=%.1f s\n" "$name" $rc "$(echo "$(date +%s.%N) - $s" | bc)" \
          "$(grep -o 'replay_seconds=[0-9.]*' "$OUT/$name.log" | cut -d= -f2 | paste -sd+ | bc)"; }
run baseline
run cache_cold   CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR=$C
run cache_warm   CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR=$C
run cache_warm2  CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR=$C
run parallel     CUEQUIVARIANCE_OPS_PARALLEL_COMPILE=1
echo "cache files: $(ls "$C" | wc -l), $(du -sh "$C" | cut -f1)"
grep -h -o '\[NVRTC_CACHE\][^:]*' "$OUT"/*.log | sort | uniq -c
