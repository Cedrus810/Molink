#!/bin/bash
# Optimized conversion (warp ballot, user 2026-11-10 "优化一波然后5090 跑一下"): rebuild + correctness smoke (run_np.sh),
# then the same timing as run_perf.sh on 181 with the new build. Not resumable (short).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NP=/home/ruigengji/molink/experiments/2026-11-10_neighbor_pairs
"$NP/run_np.sh"
RUN="$(ls -d "$NP"/runs/* | tail -1)"
grep -q 'exit=0' "$RUN/exit.txt"
grep -q 'test_neighbor_pairs_cuda: [0-9]* PASS, 0 FAIL' "$RUN/summary.txt"
export NP_BUILD="$(sed -n 's/^build=//p' "$RUN/run.txt")"
"$HERE/run_perf.sh"
