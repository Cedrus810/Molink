"""D6 冒烟:load_or_calibrate 连跑两次(第一次标定或因身份不同重标,第二次应直接读)。
用法:python d6_smoke.py <cache_dir>;180 与 181 共用同一个 cache_dir(NFS),驱动版本不同 → 各自一个文件。"""
import json
import sys

sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.analysis import calib_cache  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402

lib = bt.load()
print("identity", json.dumps(calib_cache.identity(lib), ensure_ascii=False))
for k in (1, 2):
    consts, info = calib_cache.load_or_calibrate(lib, sys.argv[1])
    print(f"call {k}: {info['action']} reason={info['reason']} path={info['path']} "
          f"region@23558={[p for p in consts['region']['points'] if p[0] == 23558]}")
