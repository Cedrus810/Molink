#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ruigengji/molink
EXP="$ROOT/experiments/2026-12-03_cueq_probe"
PROBE="$EXP/pjrt_probe"
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
PY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
PLUGIN=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
MODEL="$EXP/run_b2_4_model"

cd "$ROOT"
bash "$PROBE/build_b2_4.sh"
g++ -std=c++17 -O2 -g -Wall -Wextra -Wno-missing-field-initializers \
  -I "$ROOT/sdk/include" -I "$ENV/targets/x86_64-linux/include" \
  "$EXP/b2_4_harness.cpp" -o "$EXP/b2_4_harness" \
  -L "$ENV/targets/x86_64-linux/lib/stubs" -lcuda -ldl \
  -Wl,-rpath,"$ENV/lib"

mkdir -p "$EXP/run_b2_4" "$EXP/run_b2_4_bad_plans"
"$EXP/b2_4_harness" "$PROBE/libmolink_jax_probe_cueq.so" "$PLUGIN" "$MODEL" \
  "$EXP/run_b2_4" 5 2>&1 | tee "$EXP/run_b2_4/run.log"

"$EXP/b2_4_harness" "$PROBE/libmolink_jax_probe_cueq.so" "$PLUGIN" "$MODEL" \
  "$EXP/run_b2_4_bad_plans" 5 bad_plans 2>&1 | tee "$EXP/run_b2_4_bad_plans/run.log"

"$PY" - <<'PY'
import json
from pathlib import Path
root = Path('/home/ruigengji/molink/experiments/2026-12-03_cueq_probe')
normal = json.loads((root / 'run_b2_4/result.json').read_text())
bad = json.loads((root / 'run_b2_4_bad_plans/result.json').read_text())
checks = {
    'normal_pass': normal.get('pass') is True,
    'energy_check': normal.get('checks', {}).get('energy') is True,
    'force_check': normal.get('checks', {}).get('force') is True,
    'finite_check': normal.get('checks', {}).get('finite') is True,
    'bad_plans_rejected': bad.get('pass') is True and 'cannot open cueq record' in bad.get('error', ''),
}
result = {
    'pass': all(checks.values()),
    'checks': checks,
    'energy_error': normal.get('energy_error'),
    'force_error': normal.get('force_error'),
    'energy_noise': normal.get('energy_noise'),
    'force_noise': normal.get('force_noise'),
    'bad_plans_error': bad.get('error'),
}
(root / 'run_b2_4_result.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
if not result['pass']:
    raise SystemExit(1)
PY
