"""组 CV 节点(RMSD、路径、配位数、组心距离、回转半径)的规模化标定(2026-12-22,声明式组合 D4;
docs/DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md)。

cost.py 的 microbench(kc_microbench)只合成距离节点,组 CV 以前一律按一次 cv_bias 发射计,与实测差约两个数量级。
这里直接发射真实 kernel(力区域计划去掉 force_zero / energy_reduce),按规模测两个量:
  single:一个 cv_bias 单独发射(节点算一次)的 µs;
  group :同一个节点放进 cv_group 后,比"只有一个距离节点、同样两个消费者"的 cv_group 多出的 µs。
cv_group 里组节点逐个占用整个 block(table_bias.cu k_cv_group),所以多个节点的增量相加。
规模量 (x, y):rmsd、gyration (原子数, 1);com_distance (两组原子数之和, 1);path (原子数, 帧数);coordination (对数, p)。
有周期性时组坐标由线程 0 链式补全(随原子数线性增长),与无周期性分开标定。
结果放进 consts["cv_nodes"](cost.Model.cv_node 读),由 calib_cache.load_or_calibrate 与其他常数一起缓存。
"""
from __future__ import annotations

import copy
import statistics
import time

import numpy as np

from . import force_region

N_ATOMS = 4096
# kind: (x 点, y 点, 检验点 [(x, y)…](不参与拟合))。范围:组大小到约一千个原子;更大的沿最后一段斜率外推。
GRID = {
    "rmsd": ((4, 16, 64, 256, 1024), (1,), ((32, 1), (512, 1))),
    "gyration": ((4, 16, 64, 256, 1024), (1,), ((32, 1), (512, 1))),
    "com_distance": ((4, 16, 64, 256, 1024), (1,), ((32, 1), (512, 1))),
    "path": ((8, 64, 512), (2, 8), ((32, 5), (200, 16))),   # 逐帧叠合,随帧数线性,超出 8 帧沿斜率外推
    "coordination": ((16, 256, 2048, 16384), (6, 12), ((1024, 8), (32768, 6))),
}


def _spec(ops, pbc):
    from ..verification import systems
    spec, *_ = systems.cv_md_system(1, 0)
    spec["operators"] = ops
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    spec["system"].update(n_particles=N_ATOMS, pbc=bool(pbc), box=[4.0, 4.0, 4.0])
    return spec


def _op(name, **p):
    return {"name": name, "type": "cv_bias", "kind": "force_provider", "params": dict(p, func="harmonic", k=1.0, at=0.1),
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _factor(pairs):
    """对数 → (na, nb),na·nb = pairs(取最接近正方的整数分解)。"""
    a = int(pairs ** 0.5)
    while pairs % a:
        a -= 1
    return a, pairs // a


def _node(kind, x, y, pos):
    """(cv_bias 的 params, refs)。"""
    idx = lambda lo, n: {"indices": list(range(lo, lo + n))}  # noqa: E731
    if kind == "distance":
        return dict(kind="distance", atoms=idx(0, 2)), None
    if kind == "rmsd":
        return dict(kind="rmsd", atoms=idx(0, x), ref_file="inline"), {"": pos[:x] + 0.01 * np.sin(np.arange(3 * x)).reshape(x, 3)}
    if kind == "gyration":
        return dict(kind="gyration", atoms=idx(0, x)), None
    if kind == "com_distance":
        return dict(kind="com_distance", atoms=idx(0, x // 2), atoms_b=idx(x // 2, x - x // 2)), None
    if kind == "path":
        fr = np.asarray([pos[:x] + 0.01 * (k + 1) * np.sin(np.arange(3 * x) + k).reshape(x, 3) for k in range(y)])
        return dict(kind="path_s", atoms=idx(0, x), frames_file="inline", **{"lambda": 50.0}), {"": fr}
    if kind == "coordination":
        na, nb = _factor(x)
        return dict(kind="coordination", atoms=idx(0, na), atoms_b=idx(na, nb), r0=0.5, p=int(y)), None
    raise ValueError(kind)


def _launch_us(lib, params, refs, pbc, pos, grouped, budget_us, rounds=3):
    """去掉 force_zero / energy_reduce 后,每次发射的 µs(背靠背发射、末尾同步;rounds 轮取中位数)。"""
    names = ["a", "b"] if grouped else ["a"]
    spec = _spec([_op(nm, **copy.deepcopy(params)) for nm in names], pbc)
    r = force_region.export(spec, refs={nm: refs for nm in names} if refs else None, cse=True if grouped else False)
    keep = [d for d in r["launches"] if d["op_name"] not in ("force_zero", "energy_reduce")]
    want = "kc_tpl_cv_group" if grouped else "cv_bias"
    if [d["op_name"] for d in keep] != [want]:
        raise RuntimeError(f"cv_node_bench: 期望一次 {want} 发射,计划里是 {[d['op_name'] for d in keep]}")
    pr = force_region.Prepared(lib, dict(r, launches=keep))
    try:
        pr.set_inputs(pos, spec["system"]["box"] if pbc else None)

        def run(k):
            t0 = time.perf_counter()
            for _ in range(k):
                pr.launch()
            lib.call("kc_sync")
            return (time.perf_counter() - t0) / k * 1e6
        run(1)
        reps = int(min(200, max(1, budget_us / max(run(1), 1e-3))))
        return statistics.median(run(reps) for _ in range(rounds))
    finally:
        pr.close()


def calibrate_cv_nodes(lib, budget_us=2000.0):
    """返回 consts["cv_nodes"];budget_us = 每一轮的目标时长。"""
    from ..analysis import cost
    pos = np.random.default_rng(20261222).random((N_ATOMS, 3)) * 4.0
    out = {}
    for pbc in (0, 1):
        dp, dr = _node("distance", 2, 1, pos)
        base = _launch_us(lib, dp, dr, pbc, pos, True, 10 * budget_us)
        tab = {}

        def point(kind, x, y):
            p, r = _node(kind, x, y, pos)
            return (_launch_us(lib, p, r, pbc, pos, False, budget_us),
                    max(0.0, _launch_us(lib, p, r, pbc, pos, True, budget_us) - base))
        for kind, (xs, ys, chk) in GRID.items():
            pts = [[point(kind, x, y) for x in xs] for y in ys]
            e = {"x": list(xs), "y": list(ys), "single": [[p[0] for p in row] for row in pts],
                 "group": [[p[1] for p in row] for row in pts], "check": []}
            for x, y in chk:
                m = point(kind, x, y)
                pred = [cost.interp_grid(e, w, x, y) for w in ("single", "group")]
                e["check"].append({"x": x, "y": y, "measured_us": list(m), "predicted_us": pred})
            tab[kind] = e
        out[f"pbc{pbc}"] = {"base_group_us": base, "kinds": tab}
    return out
