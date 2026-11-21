"""复杂负载 nsys 的稳态分解(只读 sqlite)。

以 integrateLangevinMiddlePart1 的开始时刻分步,跳过前 --skip 步(预热、最小化之后的头几段),
对其余步汇总:每个 kernel 名的每步 GPU 时间(µs)、每步发射次数;每步墙钟(GPU 时间轴上相邻两步之差)
与 GPU 忙时间(kernel 区间并集)的中位数。另按 --family 规则(名字子串 → 族)给各 CV 族加总。
用法: python3 analyze_profile.py <complex.sqlite> [--skip 500] [--family hyd=hyd,q6=...]
"""
import argparse
import bisect
import sqlite3
from collections import defaultdict

import numpy as np


def union_len(iv):
    iv = sorted(iv)
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--skip", type=int, default=500)
    ap.add_argument("--family", default="")
    a = ap.parse_args()
    fam_rules = [kv.split("=", 1) for kv in a.family.split(",") if kv]
    c = sqlite3.connect(f"file:{a.sqlite}?mode=ro", uri=True)
    names = dict(c.execute("select id, value from StringIds"))
    ks = [(s, e, names[n]) for s, e, n in
          c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
    p1 = [s for s, e, n in ks if n == "integrateLangevinMiddlePart1"]
    edges = p1[a.skip:]
    nsteps = len(edges) - 1
    if nsteps < 10:
        raise SystemExit(f"only {nsteps} steady steps")
    starts = [k[0] for k in ks]
    i0, i1 = bisect.bisect_left(starts, edges[0]), bisect.bisect_left(starts, edges[-1])
    win = ks[i0:i1]
    per = defaultdict(lambda: [0, 0.0])
    for s, e, n in win:
        per[n][0] += 1
        per[n][1] += (e - s) / 1000.0
    walls, busy = [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        j0, j1 = bisect.bisect_left(starts, a_), bisect.bisect_left(starts, b_)
        walls.append((b_ - a_) / 1000.0)
        busy.append(union_len([(max(s, a_), min(e, b_)) for s, e, _ in ks[j0:j1]]) / 1000.0)
    print(f"steady steps {nsteps} (skip {a.skip}); wall/step median {np.median(walls):.1f} us "
          f"(p10 {np.percentile(walls, 10):.1f}, p90 {np.percentile(walls, 90):.1f}); "
          f"GPU busy/step median {np.median(busy):.1f} us")
    rows = sorted(per.items(), key=lambda kv: -kv[1][1])
    print(f"{'kernel':48s} {'launch/step':>11s} {'us/step':>9s} {'us/launch':>9s}")
    for n, (cnt, us) in rows:
        print(f"{n[:48]:48s} {cnt / nsteps:11.2f} {us / nsteps:9.2f} {us / cnt:9.2f}")
    if fam_rules:
        fam = defaultdict(lambda: [0.0, 0.0])
        for n, (cnt, us) in per.items():
            f = next((f for f, sub in fam_rules if sub in n), "other")
            fam[f][0] += cnt / nsteps
            fam[f][1] += us / nsteps
        print("\nfamily                launch/step   us/step")
        for f, (cnt, us) in sorted(fam.items(), key=lambda kv: -kv[1][1]):
            print(f"{f:20s} {cnt:12.2f} {us:9.2f}")


if __name__ == "__main__":
    main()
