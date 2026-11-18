"""H1-1(docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md):JAXPBSA 作为 observable_record 插件的两项实测,给 ADR-006 第 5 条用。

1. 确定性:同一进程、同一帧,analyze 重复调用 REPEAT 次,逐字段比较是否逐位相同。
2. 平移:整个溶质刚性平移 d(Å),各字段相对未平移的变化(绝对 / 相对)。网格在 build 时按参考坐标定好、
   之后不动(JAXPBSA ONLINE_PLAN 契约"网格不动、只动坐标"),所以平移改变的是离散化;物理上 ΔG 应平移不变。

体系与配置照 2026-11-15 A2(experiments/2026-11-15_jaxpbsa_observer_acceptance/a2_s4.py 的 CFG=fa):
S4 溶质 1835 原子、fluctuation_allowance 3.79 Å、精度 = jaxpbsa 默认(写进结果)。只读 JAXPBSA 仓。
输出:out/probe.json。用法:openmm_dev/bin/python probe.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-15_jaxpbsa_observer_acceptance"))

import numpy as np  # noqa: E402

import a2_s4  # noqa: E402  (system() / frames() / write_files(),CFG 默认 fa)
from molink.observer.entries.jaxpbsa import build  # noqa: E402

REPEAT = 3
FRAME_IDX = [0, 5]                       # a2_s4.FRAMES 里的第 0 与第 5 个(轨迹帧 0、9999)
SHIFTS_A = [0.01, 0.1, 0.25, 0.5, 1.0]   # 平移距离(Å)
DIRS = {"x": np.array([1.0, 0.0, 0.0]), "diag": np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)}
NUM = ["e_coul_rl", "e_lj_rl", "g_pb_complex", "g_pb_receptor", "g_pb_ligand", "delta_g_pb",
       "sasa_complex", "sasa_receptor", "sasa_ligand", "delta_g_sa", "delta_g_mmpbsa",
       "margin_A", "margin_lig_A"]
OTHER = ["iter_c", "iter_r", "iter_l", "converged", "sa_ok", "flag"]


def main():
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    sysm, top, full_pos, solute_idx, lig, ref = a2_s4.system()
    config = a2_s4.write_files(sysm, top, full_pos, solute_idx, lig, ref, HERE / "inst")
    t0 = time.monotonic()
    analyze = build(config)
    t_build = time.monotonic() - t0
    import jaxpbsa
    frames = a2_s4.frames()
    res = {"config": {"analyzer_kwargs": config["analyzer_kwargs"], "precision_bits":
                      int(np.dtype(jaxpbsa.dtype()).itemsize * 8)},
           "metadata": analyze.metadata, "build_s": t_build, "frames": {}}
    for fi in FRAME_IDX:
        q0 = frames[fi]
        t0 = time.monotonic()
        base = [analyze(q0.copy()) for _ in range(REPEAT)]
        t_call = (time.monotonic() - t0) / REPEAT
        det = {k: all(repr(b[k]) == repr(base[0][k]) for b in base[1:]) for k in NUM + OTHER}
        shifts = []
        for dname, v in DIRS.items():
            for d in SHIFTS_A:
                r = analyze(q0 + d * v)
                rec = {"dir": dname, "d_A": d}
                for k in NUM:
                    a, b = float(base[0][k]), float(r[k])
                    rec[k] = {"abs": b - a, "rel": (b - a) / abs(a) if a != 0 else None}
                for k in OTHER:
                    rec[k] = {"base": base[0][k], "shifted": r[k]}
                shifts.append(rec)
        res["frames"][str(a2_s4.FRAMES[fi])] = {"call_s": t_call, "deterministic": det,
                                                "base": {k: base[0][k] for k in NUM + OTHER},
                                                "shifts": shifts}
        print(f"frame {a2_s4.FRAMES[fi]}: call {t_call:.3f} s, deterministic all = {all(det.values())}", flush=True)
    (out_dir / "probe.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"build {t_build:.1f} s; wrote {out_dir / 'probe.json'}")


if __name__ == "__main__":
    main()
