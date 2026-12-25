#!/bin/bash
# 旧插件(df-20261222T090110)与新插件(df-20261222f,关计时)交替,各 4 次;模块库都用 20261222f
H=${MOLINK_ROOT:-$HOME/molink}/experiments/2026-12-22_substrate; cd $H
sed 's/env_180.sh" 20261222f /env_180.sh" 20261222T090110 /' run_gpu.sh > f2/run_old.sh
for k in 1 2 3 4; do echo "old $(bash f2/run_old.sh f2/base.py 2>/dev/null | tail -1)"; echo "new $(bash run_gpu.sh f2/base.py 2>/dev/null | tail -1)"; done
