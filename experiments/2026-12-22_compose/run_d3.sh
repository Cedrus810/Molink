#!/bin/bash
# D3(180;冒烟,不可续跑):jaxc 编 d3 的模型(sm_75),跑 cutoff_check.py。用法:run_d3.sh <插件 stamp> <tag>
set -eo pipefail
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_compose; source "$H/../2026-12-22_abi_v1/env_180.sh" "$1" "$2"; PY="$ENV/bin/python"
for d in b_own b_sup b_sup_edges; do D="$H/d3/$d"
  [[ -f $D/model.pjrt && $D/model.pjrt -nt $D/model.mlir ]] || "$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc" "$MOLINK_PJRT_PLUGIN" "$D/model.mlir" "$D/compile_options.pb" "$D/model.pjrt" > "$D/jaxc.log" 2>&1
  "$PY" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_75'; json.dump(m, open(p,'w'), indent=1)" "$D/meta.json"
done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
rc=0; LD_PRELOAD="$SHIM" "$PY" "$H/cutoff_check.py" "$H/d3" "$H/d3/check.json" > "$H/d3/check.txt" 2> "$H/d3/check.err" || rc=$?
cat "$H/d3/check.txt"; [[ $rc == 0 ]] || tail -n 6 "$H/d3/check.err"; exit $rc
