"""汇总 run_formal.sh 的输出:每臂各轮的阶段计时(中位数与范围),以及与同轮 base 配对的附加量。
用法:python summarize.py OUTDIR  → 打印表格并写 OUTDIR/summary.json"""
import glob
import json
import os
import statistics as st
import sys

out = sys.argv[1]
wall = {}
for line in open(os.path.join(out, "process_wall.txt")):
    k, v = line.split()
    wall[k] = float(v)
runs = {}
for p in sorted(glob.glob(os.path.join(out, "r*_*/timing.json"))):
    name = os.path.basename(os.path.dirname(p))
    r, arm = name.split("_", 1)
    t = json.load(open(p))
    t["process_wall_s"] = wall.get(name)
    runs.setdefault(arm, {})[int(r[1:])] = t

keys = ["import_s", "setup_s", "plan_s", "context_s", "first_segment_s", "steady_us_per_step", "run_s",
        "after_last_boundary_s", "process_wall_s", "ns_per_day_run"]
summary = {"arms": {}, "paired_vs_base": {}}
print(f"{'arm':5} {'n':>2} " + " ".join(f"{k:>22}" for k in keys))
for arm in ("base", "kcf", "kcu", "omm"):
    if arm not in runs:
        continue
    rs = runs[arm]
    row = {}
    for k in keys:
        v = [rs[r][k] for r in sorted(rs) if rs[r].get(k) is not None]
        row[k] = {"median": st.median(v), "min": min(v), "max": max(v), "values": v} if v else None
    summary["arms"][arm] = row
    print(f"{arm:5} {len(rs):>2} " + " ".join(
        f"{row[k]['median']:10.3f} [{row[k]['min']:.3f},{row[k]['max']:.3f}]"[:22].rjust(22) if row[k] else " " * 22
        for k in keys))

print("\npaired with base of the same round (median [min, max] over rounds):")
for arm in ("kcf", "kcu", "omm"):
    if arm not in runs or "base" not in runs:
        continue
    common = sorted(set(runs[arm]) & set(runs["base"]))
    d = {}
    for k in ("steady_us_per_step", "run_s", "process_wall_s"):
        v = [runs[arm][r][k] - runs["base"][r][k] for r in common]
        d[k] = {"median": st.median(v), "min": min(v), "max": max(v), "values": v}
    frac = [(runs[arm][r]["run_s"] - runs["base"][r]["run_s"]) / runs["base"][r]["run_s"] for r in common]
    d["run_frac"] = {"median": st.median(frac), "min": min(frac), "max": max(frac), "values": frac}
    summary["paired_vs_base"][arm] = d
    print(f"  {arm}: +{d['steady_us_per_step']['median']:.1f} µs/step [{d['steady_us_per_step']['min']:.1f}, "
          f"{d['steady_us_per_step']['max']:.1f}]; job run +{d['run_s']['median']:.2f} s "
          f"[{d['run_s']['min']:.2f}, {d['run_s']['max']:.2f}] = {100 * d['run_frac']['median']:.1f}% of base "
          f"[{100 * d['run_frac']['min']:.1f}, {100 * d['run_frac']['max']:.1f}]; process wall "
          f"+{d['process_wall_s']['median']:.2f} s")
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
