"""每个模块的 GPU 耗时(2026-12-22,F2):读 System 里开了 setProfiling 的 MOLINKForce。"""
from __future__ import annotations

import json


def collect(context, reset: bool = False) -> list:
    """[{"force": 下标, "force_group", **MOLINKForce.getModuleTimings}…];没有开计时的 MOLINKForce 时返回 []。
    会等已排队的力评估跑完。单位 µs,格式见 MOLINKForce.h。"""
    try:
        import molinkforce
    except ImportError:
        return []
    out, system = [], context.getSystem()
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if not molinkforce.MOLINKForce.isinstance(f):
            continue
        f = molinkforce.MOLINKForce.cast(f)
        if hasattr(f, "getProfiling") and f.getProfiling():
            out.append({"force": i, "force_group": f.getForceGroup(), **json.loads(f.getModuleTimings(context, reset))})
    return out


def text(timings: list) -> str:
    import os
    out = []
    for t in timings:
        out.append(f"force {t['force']}: {t['total_us']['mean']:.1f} us per evaluation ({t['samples']} samples), modules "
                   f"{t['modules_us']['mean']:.1f} us, overlap {t['overlap']:.2f}")
        out += [f"  module {m['module']} {os.path.basename(m['library'])}: {m['time_us']['mean']:.1f} us (p95 {m['time_us']['p95']:.1f})"
                for m in t["modules"]]
    return "\n".join(out)
