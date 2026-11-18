#!/usr/bin/env bash
# 修复后复验:prod(pilot 定尺 + PoC 自带 write_instance_files)与 flag(小 padding)两组,181 2080 Ti。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
F='plugin|warnings.warn'
A2_CFG=prod $PY a2_s4.py s1 2>&1 | grep -Ev "$F"
A2_CFG=prod $PY a2_s4.py sync out/sync_prod.csv 2>&1 | grep -Ev "$F" | tail -2
A2_CFG=prod $PY a2_s4.py molink out/molink_prod.csv 2>&1 | grep -Ev "$F" | tail -2
A2_CFG=prod $PY a2_s4.py compare out/sync_prod.csv - out/molink_prod.csv 2>&1 | grep -Ev "$F"
A2_CFG=flag $PY a2_s4.py sync out/sync_flag.csv 2>&1 | grep -Ev "$F" | tail -3
A2_CFG=flag $PY a2_s4.py molink out/molink_flag.csv 2>&1 | grep -Ev "$F" | tail -3
A2_CFG=flag $PY a2_s4.py compare out/sync_flag.csv - out/molink_flag.csv 2>&1 | grep -Ev "$F"
echo "RECHECK DONE"
