"""汇总 run_metad_fulda.sh:各臂各轮的 run 墙钟、稳态每步、提交耗时;与同轮 base 配对的附加量。
用法:python summarize_metad.py OUTDIR → 打印并写 OUTDIR/summary.json"""
import glob
import json
import os
import statistics as st
import sys

out = sys.argv[1]
wall = dict(line.split() for line in open(os.path.join(out, "process_wall.txt")))
runs = {}
for p in sorted(glob.glob(os.path.join(out, "r*_*/timing.json"))):
    name = os.path.basename(os.path.dirname(p))
    r, arm = name.split("_", 1)
    t = json.load(open(p))
    t["run_total_s"] = sum(t["run_s"])
    t["process_wall_s"] = float(wall[name]) if name in wall else None
    runs.setdefault(arm, {})[int(r[1:])] = t


def med(v):
    return {"median": st.median(v), "min": min(v), "max": max(v), "values": v}


summary = {"arms": {}, "paired_vs_base": {}}
for arm in ("base", "kct", "omm"):
    rs = runs.get(arm, {})
    if not rs:
        continue
    row = {k: med([rs[r][k] for r in sorted(rs) if rs[r].get(k) is not None])
           for k in ("run_total_s", "steady_us_per_step", "process_wall_s", "fit_ms_median", "upload_ms_median",
                     "plan_s")
           if any(rs[r].get(k) is not None for r in rs)}
    summary["arms"][arm] = row
    print(arm, {k: f"{v['median']:.4g} [{v['min']:.4g}, {v['max']:.4g}]" for k, v in row.items()})
for arm in ("kct", "omm"):
    if arm not in runs or "base" not in runs:
        continue
    common = sorted(set(runs[arm]) & set(runs["base"]))
    d = {k: med([runs[arm][r][k] - runs["base"][r][k] for r in common])
         for k in ("run_total_s", "steady_us_per_step", "process_wall_s")}
    d["run_frac"] = med([(runs[arm][r]["run_total_s"] - runs["base"][r]["run_total_s"]) / runs["base"][r]["run_total_s"]
                         for r in common])
    summary["paired_vs_base"][arm] = d
    print(f"  {arm} vs base: run +{d['run_total_s']['median']:.2f} s [{d['run_total_s']['min']:.2f}, "
          f"{d['run_total_s']['max']:.2f}] = {100 * d['run_frac']['median']:.1f}%; steady "
          f"+{d['steady_us_per_step']['median']:.1f} µs/step [{d['steady_us_per_step']['min']:.1f}, "
          f"{d['steady_us_per_step']['max']:.1f}]")
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
