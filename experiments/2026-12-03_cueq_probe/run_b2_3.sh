#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ruigengji/molink
EXP="$ROOT/experiments/2026-12-03_cueq_probe"
PROBE="$EXP/pjrt_probe"
PY=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python
PLUGIN=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
OPTS="$EXP/run180_a/compile_options.pb"

cd "$ROOT"
bash "$PROBE/build_b2_3.sh"
mkdir -p "$EXP/run_b2_3_b1" "$EXP/run_b2_3_vjp" "$EXP/run_b2_3_negative"

"$PROBE/jaxc_cueq" "$PLUGIN" "$EXP/run_b2_1/cueq32_forward.mlir" "$OPTS" \
  "$EXP/run_b2_3_b1/model.pjrt" "$EXP/run_b2_1/cueq32_forward.plans.txt" \
  2>&1 | tee "$EXP/run_b2_3_b1/run.log"

"$PROBE/jaxc_cueq" "$PLUGIN" "$EXP/run_b2_1/cueq32_vjp.mlir" "$OPTS" \
  "$EXP/run_b2_3_vjp/model.pjrt" "$EXP/run_b2_1/cueq32_forward_plus_vjp.plans.txt" \
  2>&1 | tee "$EXP/run_b2_3_vjp/run.log"

"$PY" - <<'PY'
from pathlib import Path
root = Path('/home/ruigengji/molink/experiments/2026-12-03_cueq_probe')
forward = (root / 'run_b2_1/cueq32_forward.plans.txt').read_text().splitlines()
bad_lib = []
for line in forward:
    if line.startswith('PRELOAD '):
        bad_lib.append('PRELOAD /nonexistent/libcue_dependency.so')
    else:
        bad_lib.append(line)
(root / 'run_b2_3_negative/plans_bad_lib.txt').write_text('\n'.join(bad_lib) + '\n')

bad_handle = []
for line in forward:
    if line.startswith('PLAN '):
        fields = line.split()
        fields[-2] = '1'
        line = ' '.join(fields)
    bad_handle.append(line)
(root / 'run_b2_3_negative/plans_bad_handle.txt').write_text('\n'.join(bad_handle) + '\n')

bad_symbol = []
for line in forward:
    if line.startswith('OPS_JAX '):
        bad_symbol.append('OPS_JAX /home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/cuequivariance_ops/lib/libcue_ops.so')
    else:
        bad_symbol.append(line)
(root / 'run_b2_3_negative/plans_bad_symbol.txt').write_text('\n'.join(bad_symbol) + '\n')
PY

expect_fail() {
  local name="$1"
  shift
  local log="$EXP/run_b2_3_negative/${name}.log"
  set +e
  "$@" >"$log" 2>&1
  local status=$?
  set -e
  if [[ "$status" -eq 0 ]]; then
    echo "expected failure did not occur: $name" >&2
    exit 1
  fi
  printf '%s\n' "$status" >"$EXP/run_b2_3_negative/${name}.status"
  echo "expected failure $name: exit $status"
}

expect_fail no_meta \
  "$PROBE/jaxc_cueq" "$PLUGIN" "$EXP/run_b2_1/cueq32_forward.mlir" "$OPTS" \
  "$EXP/run_b2_3_negative/no_meta.pjrt"

expect_fail bad_lib \
  "$PROBE/jaxc_cueq" "$PLUGIN" "$EXP/run_b2_1/cueq32_forward.mlir" "$OPTS" \
  "$EXP/run_b2_3_negative/bad_lib.pjrt" "$EXP/run_b2_3_negative/plans_bad_lib.txt"

expect_fail bad_handle \
  "$PROBE/jaxc_cueq" "$PLUGIN" "$EXP/run_b2_1/cueq32_forward.mlir" "$OPTS" \
  "$EXP/run_b2_3_negative/bad_handle.pjrt" "$EXP/run_b2_3_negative/plans_bad_handle.txt"

expect_fail bad_symbol \
  "$PROBE/jaxc_cueq" "$PLUGIN" "$EXP/run_b2_1/cueq32_forward.mlir" "$OPTS" \
  "$EXP/run_b2_3_negative/bad_symbol.pjrt" "$EXP/run_b2_3_negative/plans_bad_symbol.txt"

"$PY" - <<'PY'
import json
from pathlib import Path
root = Path('/home/ruigengji/molink/experiments/2026-12-03_cueq_probe')
neg = root / 'run_b2_3_negative'
checks = {
    'no_meta_rejected': 'uniform_1d_cuda' in (neg / 'no_meta.log').read_text(),
    'bad_lib_rejected': 'dlopen' in (neg / 'bad_lib.log').read_text(),
    'bad_handle_rejected': 'handle mismatch' in (neg / 'bad_handle.log').read_text(),
    'bad_symbol_rejected': 'dlsym compile_uniform_1d_ctypes failed' in (neg / 'bad_symbol.log').read_text(),
}
forward_json = json.loads((root / 'run_b2_3_b1/model.pjrt.json').read_text())
vjp_json = json.loads((root / 'run_b2_3_vjp/model.pjrt.json').read_text())
checks.update({
    'forward_pjrt_exists': (root / 'run_b2_3_b1/model.pjrt').stat().st_size > 0,
    'vjp_pjrt_exists': (root / 'run_b2_3_vjp/model.pjrt').stat().st_size > 0,
    'forward_meta_registered': forward_json.get('handle_mode') == 'stable' and forward_json.get('custom_calls', [{}])[0].get('target') == 'uniform_1d_cuda',
    'vjp_meta_registered': vjp_json.get('handle_mode') == 'stable' and vjp_json.get('custom_calls', [{}])[0].get('target') == 'uniform_1d_cuda',
})
result = {
    'pass': all(checks.values()),
    'checks': checks,
    'negative_exit_codes': {name: int((neg / f'{name}.status').read_text()) for name in ('no_meta', 'bad_lib', 'bad_handle', 'bad_symbol')},
    'forward_bytes': (root / 'run_b2_3_b1/model.pjrt').stat().st_size,
    'vjp_bytes': (root / 'run_b2_3_vjp/model.pjrt').stat().st_size,
}
(root / 'run_b2_3_result.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
if not result['pass']:
    raise SystemExit(1)
PY
