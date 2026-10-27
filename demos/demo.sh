#!/usr/bin/env bash
# demo.sh — one-command end-to-end demo (runs on the login node, no GPU).
# Shows: manifest validation -> IR combine -> legality -> scheduling ->
# plan.json -> dry-run replay. Fails fast with nonzero exit on violations.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

echo "== 1. module inspect (validation, incl. ARCH 5.1 side-effect contract) =="
python3 -m molink.cli module inspect sdk/examples/tool_s/manifest.yaml

echo
echo "== 2. build (combine IR + legality + schedule) =="
python3 -m molink.cli build --modules sdk/examples/tool_s/manifest.yaml --out build/

echo
echo "== 3. plan replay (dry run of the execution plan) =="
python3 -m molink.cli plan replay build/plan.json

echo
echo "== 4. negative test: bad manifest must be rejected =="
cat > /tmp/molink_bad_manifest.yaml <<'EOF'
abi_version: "0.1"
name: bad_tool
version: "0.1.0"
kind: force_provider
physics:
  result: [energy, forces]
  force_semantics: conservative_gradient
  time_policy: previous_step   # ARCH 5: forbidden
  update_interval_steps: 1
  precision_policy: fp64
  energy_units: kJ/mol
  force_units: kJ/mol/nm
  position_units: nm
buffers:
  positions: {owner: openmm, access: read, location: device}
stages:
  - {id: compute, outputs: [forces_bad]}
variants:
  - {id: cpu, device: cpu, source: bad.so}
scheduling: {}
compatibility: {openmm_min: "8.1", backend: [cpu]}
EOF
if python3 -m molink.cli module inspect /tmp/molink_bad_manifest.yaml; then
  echo "ERROR: bad manifest was accepted"; exit 1
else
  echo "OK: bad manifest rejected (time_policy=previous_step is a hard error)"
fi

echo
echo "demo complete."
