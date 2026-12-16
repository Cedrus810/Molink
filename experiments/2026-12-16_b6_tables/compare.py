"""B6 对照(2026-12-16):命令行给若干 run 目录,第一个为基准;比较 energies.csv 逐字节、events.csv 逐行(去掉中断产生、
标 unscheduled 的额外快照并列出),最终 local_<step>.npz
里的表逐位。用法:python compare.py BASE RUN [RUN ...]"""
import json
import os
import sys

import numpy as np

base, others = sys.argv[1], sys.argv[2:]
ok = True


def local(d):
    st = json.load(open(os.path.join(d, "state.json")))
    with np.load(os.path.join(d, st["local"])) as z:
        return {k: np.array(z[k]) for k in z.files}


lb = local(base)
for d in others:
    same = open(os.path.join(base, "energies.csv"), "rb").read() == open(os.path.join(d, "energies.csv"), "rb").read()
    ok &= same
    print(f"{os.path.basename(d)} energies.csv: identical {same}")
    # events.csv:续跑的运行在中断处多一个额外快照(P0.3 标 unscheduled),去掉它们再逐行比较,并列出
    eb = open(os.path.join(base, "events.csv")).read().splitlines()
    eo = open(os.path.join(d, "events.csv")).read().splitlines()
    extra = [ln for ln in eo if "unscheduled" in ln and ln not in eb]
    same = [ln for ln in eo if ln not in extra] == eb
    ok &= same
    print(f"{os.path.basename(d)} events.csv: identical apart from extra snapshots {same}; extra {extra}")
    lo = local(d)
    same = set(lo) == set(lb) and all(np.array_equal(lo[k], lb[k]) for k in lb)
    ok &= same
    print(f"{os.path.basename(d)} final tables: identical {same}")
print("compare", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
