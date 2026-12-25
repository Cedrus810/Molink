"""cv_group(ABI 16,2026-12-16;P2.1 通用 CSE,P2.3 共享计算进融合划分)。

用户 2026-12-16 对底座 TODO P2.1–P2.5 说"开干"。

判据同 test_cv_bias(kernel 对 kernel 时也用它):能量相对 1e-12,力 ≤ 1e-10·max(max|F|, 1)。分组计划与不分组计划
算的是同一组 CV 与偏置,只是同一 CV 只算一次、施力合并成一次,累加次序不同。
"""
import copy

import numpy as np
import pytest

from kernelcraft.lowering import templates as tpl
from kernelcraft.runtime import force_region
from kernelcraft.verification import systems

GRP = list(range(0, 16))


@pytest.fixture(scope="module")
def lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        lib = bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")
    if int(lib.raw("kc_abi_version")) < 16:
        pytest.skip("库早于 ABI 16(没有 cv_group)")
    return lib


def _spec(ops):
    spec, _m, x, _v, _r = systems.cv_md_system(0, 0)
    spec["operators"] = list(ops)
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


def _o(name, typ, **p):
    return {"name": name, "type": typ, "kind": "force_provider", "params": p,
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _ref(x, seed=0):
    rng = np.random.default_rng(seed)
    return x[GRP] + rng.normal(scale=0.06, size=(len(GRP), 3)) + np.array([0.2, -0.4, 0.9])


def _frames(x, nfr=5, seed=3):
    rng = np.random.default_rng(seed)
    dirv = rng.normal(size=(len(GRP), 3)) * 0.05
    return np.asarray([x[GRP] + (k - 2) * dirv + rng.normal(scale=0.01, size=(len(GRP), 3)) for k in range(nfr)])


def _table_1d(nx=21, seed=0):
    from kernelcraft.runtime.table_spline import n_coefficients
    rng = np.random.default_rng(seed)
    return rng.normal(size=n_coefficients((nx,)))


def _mixed_ops():
    """八种 CV,每种至少两个消费者;另有 squared 不同的两个 RMSD 偏置、同一组帧上的 path_s 与 path_z、
    一张 2D 表(二面角 × 距离)与 cv_bias 共用节点、cv_rmsd_bias 与 cv_bias(rmsd)共用节点。"""
    T = {"indices": [0, 1, 2, 3]}
    D = {"indices": [2, 7]}
    Dr = {"indices": [7, 2]}  # 反向的同一对
    A = {"indices": [3, 4, 5]}
    G = {"indices": GRP}
    C = dict(atoms={"indices": list(range(0, 8))}, atoms_b={"indices": list(range(5, 20))}, r0=0.35, p=6)
    M = dict(atoms={"indices": list(range(0, 6))}, atoms_b={"indices": list(range(10, 18))})
    Y = dict(atoms={"indices": list(range(2, 16))})
    ops = [
        _o("t1", "cv_bias", kind="torsion", atoms=T, func="harmonic", k=3.0, at=0.4),
        _o("t2", "cv_bias", kind="torsion", atoms={"indices": [3, 2, 1, 0]}, func="upper_wall", k=5.0, at=-2.0),
        _o("d1", "cv_bias", kind="distance", atoms=D, func="harmonic", k=100.0, at=0.3),
        _o("d2", "cv_bias", kind="distance", atoms=Dr, func="lower_wall", k=50.0, at=0.9),
        _o("a1", "cv_bias", kind="angle", atoms=A, func="harmonic", k=4.0, at=1.5),
        _o("a2", "cv_bias", kind="angle", atoms={"indices": [5, 4, 3]}, func="upper_wall", k=4.0, at=0.5),
        _o("r1", "cv_bias", kind="rmsd", atoms=G, ref_file="unused.npy", func="harmonic", k=200.0, at=0.05),
        _o("r2", "cv_bias", kind="rmsd", atoms=G, ref_file="unused.npy", squared=1, func="upper_wall", k=900.0, at=0.0),
        _o("r3", "cv_rmsd_bias", group=G, ref_file="unused.npy", k=150.0, at=0.08),
        _o("p1", "cv_bias", kind="path_s", atoms=G, frames_file="unused.npy", func="harmonic", k=2.0, at=2.5,
           **{"lambda": 40.0}),
        _o("p2", "cv_bias", kind="path_z", atoms=G, frames_file="unused.npy", func="upper_wall", k=30.0, at=-0.3,
           **{"lambda": 40.0}),
        _o("c1", "cv_bias", kind="coordination", func="harmonic", k=1.0, at=2.0, **C),
        _o("c2", "cv_bias", kind="coordination", func="upper_wall", k=3.0, at=1.0, **C),
        _o("m1", "cv_bias", kind="com_distance", func="harmonic", k=20.0, at=0.4, **M),
        _o("m2", "cv_bias", kind="com_distance", func="lower_wall", k=20.0, at=1.4, **M),
        _o("y1", "cv_bias", kind="gyration", func="harmonic", k=40.0, at=0.2, **Y),
        _o("y2", "cv_bias", kind="gyration", func="upper_wall", k=40.0, at=0.1, **Y),
        _o("tb", "cv_table_bias", table="T2", kind="torsion", atoms=T, lo=-np.pi, hi=np.pi, nx=13,
           kind2="distance", atoms2=D, lo2=0.0, hi2=1.5, ny=11, periodic=0),
    ]
    return ops


def _refs(x):
    ref, fr = _ref(x), _frames(x)
    return {"r1": {"": ref}, "r2": {"": ref}, "r3": ref, "p1": {"": fr}, "p2": {"": fr}}


def _run(lib, spec, x, refs, **kw):
    r = force_region.export(copy.deepcopy(spec), refs=refs, **kw)
    f, e = force_region.run(lib, r, x, np.asarray(spec["system"]["box"], dtype=np.float64))
    return r, f, e


def _close(f, e, fo, eo):
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())


def _with_table(spec, seed=1):
    from kernelcraft.runtime.table_spline import n_coefficients
    for o in spec["operators"]:
        if o["type"] == "cv_table_bias":
            o["params"]["coeff_file"] = "unused"
    return spec


def _table_coeffs(op):
    from kernelcraft.runtime.table_spline import n_coefficients
    return np.random.default_rng(7).normal(size=n_coefficients(tpl.table_shape(op["params"])))


def test_group_matches_separate_launches(lib):
    spec, x = _spec(_mixed_ops())
    refs = _refs(x)
    coeffs = _table_coeffs(spec["operators"][-1])
    r0 = force_region.export(copy.deepcopy(spec), refs=refs)
    r1 = force_region.export(copy.deepcopy(spec), refs=refs, cse=True)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    f0, e0 = force_region.run(lib, r0, x, box, tables={"T2": coeffs})
    f1, e1 = force_region.run(lib, r1, x, box, tables={"T2": coeffs})
    _close(f1, e1, f0, e0)
    assert abs(e0) > 1.0 and float(np.abs(f0).max()) > 1.0  # 偏置确实起作用
    names = [d["op_name"] for d in r1["launches"]]
    assert names.count("kc_tpl_cv_group") == 1 and "cv_bias" not in names and "cv_rmsd_bias" not in names
    (lw,) = r1["explain"]["cse"]["lowered"].values()
    # 请求:17 个单轴算子 + 2D 表的 2 个轴 = 19;唯一:二面角、距离、角度、RMSD、路径、配位数、组心距离、回转半径 = 8
    assert lw == {"kind": "cv", "requested": 19, "unique": 8}
    assert r1["explain"]["launches"] == r0["explain"]["launches"] - 18 + 1 - 0


def test_default_plan_unchanged():
    """cse 缺省 False:计划与不写 cse 时逐项相同(没有 cvgroup)。"""
    spec, x = _spec(_mixed_ops())
    refs = _refs(x)
    a = force_region.export(copy.deepcopy(spec), refs=refs)
    b = force_region.export(copy.deepcopy(spec), refs=refs, cse=False)
    assert a["launches"] == b["launches"] and a["slots"] == b["slots"]
    assert "kc_tpl_cv_group" not in [d["op_name"] for d in a["launches"]]


def test_records_and_partials_per_consumer(lib):
    """每个消费者的能量分量与 cv record 仍各自写:对单个算子分别导出求和,与分组计划的总能量一致。"""
    spec, x = _spec(_mixed_ops()[:6])
    refs = _refs(x)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    tot = 0.0
    for o in spec["operators"]:
        s1, _ = _spec([o])
        _f, e = force_region.run(lib, force_region.export(s1, refs=refs), x, box)
        tot += e
    _f, e = force_region.run(lib, force_region.export(copy.deepcopy(spec), refs=refs, cse=True), x, box)
    assert abs(e - tot) <= 1e-12 * max(abs(tot), 1.0)


def test_global_binding_inside_group():
    spec, x = _spec(_mixed_ops())
    r = force_region.export(copy.deepcopy(spec), refs=_refs(x), cse=True,
                            globals_map={"d2.k": "kd", "d2.at": "atd", "r3.at": "atr"})
    for q in r["params"]:
        d = r["slots"][q["slot"]]
        assert q["kind"] == "static" and d["key"].endswith(".dbls")
        assert d["data"][q["index"]] == q["default"], q


def test_table_update_reaches_group(lib):
    spec, x = _spec(_mixed_ops())
    refs = _refs(x)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    r0 = force_region.export(copy.deepcopy(spec), refs=refs)
    r1 = force_region.export(copy.deepcopy(spec), refs=refs, cse=True)
    assert set(r1["tables"]) == {"T2"}
    c = _table_coeffs(spec["operators"][-1]) * 3.0
    f0, e0 = force_region.run(lib, r0, x, box, tables={"T2": c})
    f1, e1 = force_region.run(lib, r1, x, box, tables={"T2": c})
    _close(f1, e1, f0, e0)


def test_torsion_bias_consumer(lib):
    """二面角模板偏置作为 cv_group 消费者(func 4):与 kc_tpl_torsion_batch / 单独发射一致。"""
    T = {"indices": [0, 1, 2, 3]}
    ops = [_o("tq", "cv_torsion_bias", atoms=T, func=f, n=n, c=1.3, x0=0.4, k=7.0, at=0.2)
           for f, n in (("none", 1), ("cos", 2), ("sin", 3))]
    ops.append(_o("tw", "cv_bias", kind="torsion", atoms=T, func="harmonic", k=3.0, at=0.4))
    for k, o in enumerate(ops):
        o["name"] = f"{o['name']}{k}"
    spec, x = _spec(ops)
    from kernelcraft.analysis import fusion
    from kernelcraft.analysis.build import build_step_ir
    ir = build_step_ir(copy.deepcopy(spec))
    fp = fusion.propose(ir, cvgroup=True)
    (cg,) = [g for g in fp["accepted"] if g["kind"] == "cvgroup"]
    assert len(cg["join"]) == 3
    # 手动并入(cost.select 的 join 决定在 test_join_decision_follows_cost_model 里测)
    cg["members"] = sorted(cg["members"] + cg["join"], key=ir["topo_order"].index)
    cg["types"] = [next(o["type"] for o in ir["operators"] if o["id"] == m) for m in cg["members"]]
    fp["accepted"] = [cg]
    from kernelcraft.runtime import executor
    n = spec["system"]["n_particles"]
    plan = executor.lower(ir, spec, np.ones(n), np.zeros((n, 3)), np.zeros((n, 3)), fusion_plan=fp)
    assert [bt for bt in plan.fused.values()][0]["cse"] == {"kind": "cv", "requested": 4, "unique": 1}
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    f0, e0 = force_region.run(lib, force_region.export(copy.deepcopy(spec), fuse=False), x, box)
    # 经 export 走一遍:用合成常数表让 cost.select 选并入
    r = force_region.export(copy.deepcopy(spec), cse="auto", cost_consts=_consts(join_cheap=True))
    names = [d["op_name"] for d in r["launches"]]
    assert names.count("kc_tpl_cv_group") == 1 and "kc_tpl_torsion_batch" not in names, names
    f1, e1 = force_region.run(lib, r, x, box)
    _close(f1, e1, f0, e0)


def _consts(join_cheap=True, cvg_cheap=True):
    k = lambda pts: {"points": pts, "local_bytes": 0, "blocks_per_sm": 4}  # noqa: E731
    kern = {"kick_drift": k([[1, 3.0], [1000, 4.0]]), "kick": k([[1, 2.5], [1000, 3.0]]),
            "tors": k([[1, 5.0], [32, 7.0]]), "tsh": k([[1, 6.0], [64, 7.0]]),
            "cvb": k([[1, 6.0]]),
            "cvg": k([[1, 6.5 if cvg_cheap else 600.0], [256, 9.0 if cvg_cheap else 900.0]])}
    if not join_cheap:  # 二面角 batch 极便宜、cv_group 每多一个消费者很贵:不该并入
        kern["tors"] = k([[1, 0.5], [32, 0.6]])
        kern["cvg"] = k([[1, 6.5], [2, 40.0], [256, 90.0]])
    return {"model": "piecewise_linear", "n_sm": 68, "t_launch_us": 2.0, "kernels": kern}


def test_cvgroup_decision_follows_cost_model():
    spec, x = _spec(_mixed_ops())
    refs = _refs(x)
    rc = force_region.export(copy.deepcopy(spec), refs=refs, cse="auto", cost_consts=_consts(cvg_cheap=True))
    ru = force_region.export(copy.deepcopy(spec), refs=refs, cse="auto", cost_consts=_consts(cvg_cheap=False))
    assert "kc_tpl_cv_group" in [d["op_name"] for d in rc["launches"]]
    assert "kc_tpl_cv_group" not in [d["op_name"] for d in ru["launches"]]
    # 不分组时计划与 cse=False 相同
    r0 = force_region.export(copy.deepcopy(spec), refs=refs, cost_consts=_consts(cvg_cheap=False))
    assert ru["launches"] == r0["launches"]


def test_join_decision_follows_cost_model():
    T = {"indices": [0, 1, 2, 3]}
    ops = [_o(f"tq{k}", "cv_torsion_bias", atoms=T, func="cos", n=k + 1, c=1.0, x0=0.1, k=2.0, at=0.0) for k in range(3)]
    ops += [_o("tw", "cv_bias", kind="torsion", atoms=T, func="harmonic", k=3.0, at=0.4),
            _o("tu", "cv_bias", kind="torsion", atoms=T, func="upper_wall", k=3.0, at=1.0)]
    spec, _x = _spec(ops)
    from kernelcraft.analysis import cost, fusion
    from kernelcraft.analysis.build import build_step_ir
    for cheap, want in ((True, "join"), (False, "stay")):
        ir = build_step_ir(copy.deepcopy(spec))
        fp = cost.select(ir, fusion.propose(ir, cvgroup=True), cost.Model(_consts(join_cheap=cheap)),
                         torsion_share=True)
        (dj,) = [d for d in fp["decisions"] if d["kind"] == "cvgroup_join"]
        assert dj["chosen"] == want, dj
        assert set(dj["options_us"]) == {"join", "stay"}


def test_cse_report_sees_cv_family():
    from kernelcraft.analysis import cse
    from kernelcraft.analysis.build import build_step_ir
    spec, x = _spec(_mixed_ops()[:4])
    rep = cse.report(build_step_ir(copy.deepcopy(spec)), True)
    assert rep["duplicated"] and rep["kinds"]["torsion"] == {"requested": 2, "unique": 1}
    assert rep["kinds"]["pair"] == {"requested": 2, "unique": 1}


# ---- 2026-12-22(声明式组合 D4):cv_torsion_table_bias 并入 cv_group;组 CV 节点按规模标定

def _torsion_table_ops():
    T, T2 = {"indices": [0, 1, 2, 3]}, {"indices": [1, 2, 3, 4]}
    return [_o("w1", "cv_torsion_table_bias", atoms=T, nx=25, table="TA"),
            _o("w2", "cv_torsion_table_bias", atoms=T, atoms2=T2, nx=13, ny=17, table="TB"),
            # 同一张 1D 表、同一个二面角,写成通用表偏置;再加一个共用节点的普通偏置
            _o("w3", "cv_table_bias", table="TA", kind="torsion", atoms=T, lo=-np.pi, hi=np.pi, nx=25, periodic=1),
            _o("w4", "cv_bias", kind="torsion", atoms=T2, func="harmonic", k=3.0, at=0.4)]


def test_torsion_table_bias_joins_group(lib):
    from test_torsion_table import _periodic_values
    from kernelcraft.runtime import table_spline as ts
    spec, x = _spec(_torsion_table_ops())
    tabs = {"TA": ts.coefficients(_periodic_values((25,), 1), (25,)),
            "TB": ts.coefficients(_periodic_values((13, 17), 2), (13, 17))}
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    r0 = force_region.export(copy.deepcopy(spec))
    r1 = force_region.export(copy.deepcopy(spec), cse=True)
    f0, e0 = force_region.run(lib, r0, x, box, tables=tabs)
    f1, e1 = force_region.run(lib, r1, x, box, tables=tabs)
    _close(f1, e1, f0, e0)
    assert abs(e0) > 1.0 and float(np.abs(f0).max()) > 1.0
    names = [d["op_name"] for d in r1["launches"]]
    assert names.count("kc_tpl_cv_group") == 1 and "cv_torsion_table_bias" not in names and "cv_table_bias" not in names
    assert {k: t["count"] for k, t in r1["tables"].items()} == {k: t["count"] for k, t in r0["tables"].items()}
    (low,) = [v for v in r1["explain"]["cse"]["lowered"].values()]
    assert low == {"kind": "cv", "requested": 5, "unique": 2}


def test_group_node_cost_uses_size_calibration():
    from kernelcraft.analysis import cost
    c = _consts()
    m0 = cost.Model(c)
    assert m0.cv_group(1, 2, [("rmsd", 100, 1)]) == m0.kern("cvg", 1) + m0.cv_single()  # 没有 cv_nodes:同以前
    e = {"x": [10, 100], "y": [2, 8], "single": [[20.0, 110.0], [80.0, 440.0]], "group": [[10.0, 100.0], [40.0, 400.0]]}
    c["cv_nodes"] = {"pbc1": {"kinds": {"path": e}}}
    m = cost.Model(c)
    assert m.cv_node(("path", 55, 5), "group", True) == pytest.approx((55.0 + 220.0) / 2)
    assert m.cv_node(("path", 100, 14), "group", True) == pytest.approx(700.0)       # 帧数超出:沿最后一段斜率
    assert m.cv_node(("path", 5, 1), "group", True) == pytest.approx(10.0)           # 小于最小点:取最小点
    assert m.cv_unfused(2, [("path", 100, 2)] * 2, True) == pytest.approx(2 * 110.0)
    assert m.cv_node(("path", 55, 5), "group", False) == m.cv_single()               # 这一类没有标定


def test_calibration_cache_extends_missing_group_nodes(lib, tmp_path, monkeypatch):
    import json
    from kernelcraft.analysis import calib_cache
    from kernelcraft.runtime import cv_node_bench as nb
    ident = calib_cache.identity(lib)
    consts = {**_consts(), "region": {"points": [[1000, 5.0]]}}
    consts["kernels"].update({k: consts["kernels"]["cvb"] for k in ("s", "f", "reduce", "block", "dist")})
    path = calib_cache.cache_path(ident, tmp_path)
    path.write_text(json.dumps({"schema": calib_cache.SCHEMA, "identity": ident, "consts": consts}))
    monkeypatch.setattr(nb, "GRID", {"gyration": ((16, 64), (1,), ((32, 1),))})
    got, info = calib_cache.load_or_calibrate(lib, tmp_path, log=lambda s: None)
    assert info["action"] == "extended" and set(got["cv_nodes"]) == {"pbc0", "pbc1", "library"}
    assert got["kernels"] == consts["kernels"]  # 其余常数照旧
    assert min(got["cv_nodes"]["pbc1"]["kinds"]["gyration"]["single"][0]) > 0
    _again, info = calib_cache.load_or_calibrate(lib, tmp_path, log=lambda s: None)
    assert info["action"] == "loaded"
    data = json.loads(path.read_text())
    data["consts"]["cv_nodes"]["library"] = [1, 2]   # 换了一份库:重测这一段
    path.write_text(json.dumps(data))
    _again, info = calib_cache.load_or_calibrate(lib, tmp_path, log=lambda s: None)
    assert (info["action"], info["reason"]) == ("extended", "库文件变了")
