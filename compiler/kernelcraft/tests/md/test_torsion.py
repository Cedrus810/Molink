"""cv_torsion_bias(M-D 第二段,2026-11-23;用户:"molink 做"二面角 + cos / sin"示范")。

定义:openmm-ES physics_contract §1(torsion,(−π, π],PLUMED 符号)、§1.6(trig)、§2(harmonic)。
无 GPU 的部分:注册表 / 前端 / 融合分组 / 共享项计数。
GPU 部分(力区域计划,unfused 与 fused):
- 能量 vs oracle 逐算子之和:同一解析式,判据相对 1e-12(与 test_force_region 的能量判据同);
- 力 vs oracle:oracle 的力是复数步长求导(与 kernel 的解析梯度不共享公式,无减法误差)。本机对 300 个随机构型
  核对过 oracle 与 Blondel–Karplus 解析式(该式另对有限差分核对过)相对差 ≤ 6.1e-14
  (experiments/2026-11-23_md2_torsion/RESULTS.md);判据 max|ΔF| ≤ 1e-10·max(max|F|, 1)(约 1000 倍余量)。
  第一版 oracle 用中心有限差分、判据 1e-6,近共线构型上 FD 截断误差到 3e-4,判据没有依据,已改;
- fused vs unfused:tolerance/kernelcraft-v1/base.json 的 template_vs_unfused_force(同 test_force_region);
- PBC:把一部分原子整体平移一个盒长,结果与平移前在同一判据内。
"""
import copy

import numpy as np
import pytest

from kernelcraft.analysis import cse, fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.frontends import validate as fv
from kernelcraft.operators import oracle
from kernelcraft.verification import systems


def _tors(name, atoms, func="none", n=1, x0=0.0, c=1.0, k=10.0, at=0.5):
    return {"name": name, "type": "cv_torsion_bias", "kind": "force_provider",
            "params": {"atoms": {"indices": list(atoms)}, "func": func, "n": n, "x0": x0, "c": c, "k": k, "at": at},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


QUADS = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19), (20, 21, 22, 23)]


def _ops_c2_like():
    """PTP1B C2 的形状:6 个二面角各带 φ / cos φ / sin φ 三个偏置 + 2 个只带 φ 的二面角 = 20 个算子。
    中心取 ±π 附近一个(检查周期折回)、cos 的 n = 2 一个、x0 / c 非默认一个。"""
    ops = []
    for q, a in enumerate(QUADS):
        ops.append(_tors(f"t{q}", a, at=3.1 if q == 0 else 0.5 + 0.1 * q))
        ops.append(_tors(f"c{q}", a, "cos", n=2 if q == 1 else 1, k=50.0, at=0.2))
        ops.append(_tors(f"s{q}", a, "sin", x0=0.3 if q == 2 else 0.0, c=1.5 if q == 2 else 1.0, k=50.0, at=-0.1))
    ops.append(_tors("chi1", (24, 25, 26, 27), at=-3.0))
    ops.append(_tors("chi2", (25, 26, 27, 28)))
    return ops


def _spec(ops):
    spec, m, x, v, refs = systems.cv_md_system(0, 0)
    spec["operators"] = list(ops)
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


# ---------------------------------------------------------------- 无 GPU


def test_frontend_rejects_bad_atoms():
    bad = _tors("b", (0, 1, 2))
    spec, _ = _spec([bad])
    codes = lambda sp: {dd.code for dd in fv.validate_spec(sp, check_files=False)}
    assert "KC-P108" in codes(spec)
    spec2, _ = _spec([_tors("b", (0, 1, 1, 2))])
    assert "KC-P108" in codes(spec2)
    spec3, _ = _spec([_tors("b", (0, 1, 2, 3), func="tan")])
    assert "KC-P106" in codes(spec3)


def test_all_twenty_in_one_batch():
    spec, _ = _spec(_ops_c2_like())
    ir = build_step_ir(spec)
    fp = fusion.propose(ir)
    groups = [g for g in fp["accepted"] if g["types"][0] == "cv_torsion_bias"]
    assert len(groups) == 1 and len(groups[0]["members"]) == 20
    assert groups[0]["lowering"] == "kc_tpl_torsion_batch"


def test_cse_counts_torsion_sharing():
    spec, _ = _spec(_ops_c2_like())
    r = cse.report(build_step_ir(spec), spec["system"]["pbc"])
    assert r["kinds"]["torsion"] == {"requested": 20, "unique": 8}   # 6 × 3 + 2;唯一 6 + 2
    assert r["kinds"]["point"]["unique"] == 6 * 4 + 5                  # chi1 / chi2 共用 3 个原子
    ex = {tuple(e["key"][0]): e for e in r["shared"]["torsion"]["examples"]}
    assert sorted(ex[(0, 1, 2, 3)]["users"]) == ["c0", "s0", "t0"]


def test_reversed_atoms_same_torsion_key():
    spec, _ = _spec([_tors("a", (0, 1, 2, 3)), _tors("b", (3, 2, 1, 0), "cos")])
    r = cse.report(build_step_ir(spec), spec["system"]["pbc"])
    assert r["kinds"]["torsion"] == {"requested": 2, "unique": 1}


def test_oracle_reversed_atoms_same_angle():
    _spec_, x = _spec([])[0], _spec([])[1]
    from kernelcraft.operators.oracle.cv import torsion_angle
    box = _spec_["system"]["box"]
    assert torsion_angle(x, (0, 1, 2, 3), box) == pytest.approx(torsion_angle(x, (3, 2, 1, 0), box), abs=1e-14)


# ---------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


def _oracle_sum(spec, x):
    box = spec["system"]["box"] if spec["system"]["pbc"] else None
    e, f = 0.0, np.zeros_like(x)
    for o in spec["operators"]:
        r = oracle.evaluate(o["type"], o["params"], x, box=box)
        e += r["energy"]
        f += r["forces"]
    return e, f


def _region(lib, spec, x, fuse):
    from kernelcraft.runtime import force_region
    r = force_region.export(copy.deepcopy(spec), fuse=fuse)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    f, e = force_region.run(lib, r, x, box)
    return r, f, e


@pytest.mark.parametrize("fuse", [False, True])
def test_region_vs_oracle(lib, fuse):
    spec, x = _spec(_ops_c2_like())
    r, f, e = _region(lib, spec, x, fuse)
    eo, fo = _oracle_sum(spec, x)
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())
    assert float(np.abs(fo).max()) > 1.0  # 用例确实有力(偏置中心不在当前值上)
    if fuse:  # 默认 torsion_cse=False:仍是 batch(共享模板见下面 test_cse_*)
        assert any(d["op_name"] == "kc_tpl_torsion_batch" for d in r["launches"])
        assert r["explain"]["kernels_per_region"] < 20


def test_fused_vs_unfused(lib):
    from kernelcraft.verification.tolerance import DEFAULT, Policy
    tau = Policy(DEFAULT.parents[1] / "kernelcraft-v1" / "base.json").items["template_vs_unfused_force"]["tau"]
    spec, x = _spec(_ops_c2_like())
    _r, fu, eu = _region(lib, spec, x, False)
    _r, ff, ef = _region(lib, spec, x, True)
    assert float(np.abs(ff - fu).max() / np.abs(fu).max()) <= tau
    assert abs(ef - eu) <= 1e-12 * max(abs(eu), 1.0)


def test_pbc_image_invariance(lib):
    spec, x = _spec(_ops_c2_like())
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    x2 = x.copy()
    x2[[1, 6, 11, 26]] += box * np.array([1.0, -1.0, 2.0])  # 二面角中间原子挪一个 / 两个盒长
    _r, f1, e1 = _region(lib, spec, x, True)
    _r, f2, e2 = _region(lib, spec, x2, True)
    assert abs(e1 - e2) <= 1e-10 * max(abs(e1), 1.0)
    assert float(np.abs(f1 - f2).max()) <= 1e-9 * max(float(np.abs(f1).max()), 1.0)


def test_microbench_and_kernel_info(lib):
    import ctypes as C
    out, sm = (C.c_int * 4)(), (C.c_int * 1)()
    lib.call("kc_kernel_info", 9, out, sm)
    assert out[0] > 0 and out[3] > 0
    ms = C.c_double()
    lib.call("kc_microbench", 9, 4, 20, C.byref(ms))
    assert 0 < ms.value < 1.0


# ---------------------------------------------------------------- torsion CSE lowering(ABI 13,2026-12-08)
# docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 1 条:共享几何在计划里只求值一次,保留各自参数、求导与力累加;
# 验收:实际计划里的求值次数、逐项能量 / 总力、改参后的结果。


def _export(spec, **kw):
    from kernelcraft.runtime import force_region
    return force_region.export(copy.deepcopy(spec), **kw)


def _shared_launch(r):
    return [d for d in r["launches"] if d["op_name"] == "kc_tpl_torsion_shared"]


def test_cse_lowering_plan():
    spec, _ = _spec(_ops_c2_like())
    r = _export(spec, torsion_cse=True)
    (d,) = _shared_launch(r)
    assert d["ints"][:3] == [spec["system"]["n_particles"], 20, 8]   # 20 个成员、8 个唯一二面角 = 8 个线程
    assert not any(x["op_name"] == "kc_tpl_torsion_batch" for x in r["launches"])
    (low,) = r["explain"]["cse"]["lowered"].values()
    assert low == {"kind": "torsion", "requested": 20, "unique": 8}
    # 分组表:成员表 8×20 之后,8 组 (a0..a3, start, count),再成员序 20 个
    slot = r["slots"][d["slots"][2]]
    ints = slot["data"]
    gt = ints[8 * 20: 8 * 20 + 6 * 8]
    assert [gt[6 * g + 5] for g in range(8)] == [3] * 6 + [1, 1]
    assert sorted(ints[8 * 20 + 6 * 8:]) == list(range(20))
    rb = _export(spec)  # 默认关:与 ABI 12 同一份 batch 计划
    assert any(x["op_name"] == "kc_tpl_torsion_batch" for x in rb["launches"]) and not _shared_launch(rb)
    assert "lowered" not in rb["explain"]["cse"]
    assert rb == _export(spec, torsion_cse=False)


def test_no_duplicate_keeps_batch():
    spec, _ = _spec([_tors(f"t{q}", a) for q, a in enumerate(QUADS)])
    r = _export(spec, torsion_cse=True)
    assert not _shared_launch(r) and any(x["op_name"] == "kc_tpl_torsion_batch" for x in r["launches"])
    assert "cse" not in r["explain"] or "lowered" not in r["explain"]["cse"]
    assert r == _export(spec)   # 没有重复:开关不改变计划


def test_cse_binding_positions():
    """全局参数绑定的位置不变(成员表、dbls 保持成员序):c0.k、s3.at 指向静态 dbls 里本成员的那一格。"""
    spec, _ = _spec(_ops_c2_like())
    r = _export(spec, torsion_cse=True, globals_map={"c0.k": "kc0", "s3.at": "as3"})
    names = [o["name"] for o in spec["operators"]]
    for p in r["params"]:
        assert p["kind"] == "static"
        data = r["slots"][p["slot"]]["data"]
        assert data[p["index"]] == p["default"]
        opname, pname = p["param"].rsplit(".", 1)
        assert p["index"] == 4 * names.index(opname) + {"k": 0, "at": 1}[pname]


def test_cse_vs_batch_vs_oracle(lib):
    from kernelcraft.runtime import force_region
    from kernelcraft.verification.tolerance import DEFAULT, Policy
    tau = Policy(DEFAULT.parents[1] / "kernelcraft-v1" / "base.json").items["template_vs_unfused_force"]["tau"]
    spec, x = _spec(_ops_c2_like())
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    fs, es = force_region.run(lib, _export(spec, torsion_cse=True), x, box)
    fb, eb = force_region.run(lib, _export(spec), x, box)
    assert es == eb   # 能量逐位相同:各成员同式、同几何(成员原子序与分组相同),energy_reduce 同序
    assert float(np.abs(fs - fb).max() / np.abs(fb).max()) <= tau
    eo, fo = _oracle_sum(spec, x)
    assert float(np.abs(fs - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0)


def test_cse_reversed_and_mixed(lib):
    """同一二面角正反两种原子序 + 只出现一次的二面角:分组 2 + 1,结果对 oracle。"""
    ops = [_tors("a", (0, 1, 2, 3), at=1.0), _tors("b", (3, 2, 1, 0), "cos", n=3, k=40.0, at=0.3),
           _tors("c", (3, 2, 1, 0), "sin", x0=0.2, c=2.0, k=30.0), _tors("d", (4, 5, 6, 7))]
    spec, x = _spec(ops)
    r = _export(spec, torsion_cse=True)
    (d,) = _shared_launch(r)
    assert d["ints"][1:3] == [4, 2]
    from kernelcraft.runtime import force_region
    f, e = force_region.run(lib, r, x, np.asarray(spec["system"]["box"], dtype=np.float64))
    eo, fo = _oracle_sum(spec, x)
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0)


def test_cse_changed_parameters(lib):
    """改参:按计划 params 记的位置改静态 dbls(模块对 setParameter 做的事),结果对用新参数算的 oracle。"""
    from kernelcraft.runtime import force_region
    spec, x = _spec(_ops_c2_like())
    r = _export(spec, torsion_cse=True, globals_map={"c0.k": "kc0", "t1.at": "at1"})
    new = {"c0.k": 123.0, "t1.at": -2.5}
    for p in r["params"]:
        r["slots"][p["slot"]]["data"][p["index"]] = new[p["param"]]
    spec2 = copy.deepcopy(spec)
    for o in spec2["operators"]:
        for q, v in new.items():
            if q.startswith(o["name"] + "."):
                o["params"][q.split(".")[1]] = v
    f, e = force_region.run(lib, r, x, np.asarray(spec["system"]["box"], dtype=np.float64))
    eo, fo = _oracle_sum(spec2, x)
    e1, _ = _oracle_sum(spec, x)
    assert abs(eo - e1) > 1.0  # 改参确实改变了结果
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0)


def test_shared_kernel_info(lib):
    import ctypes as C
    out, sm = (C.c_int * 4)(), (C.c_int * 1)()
    lib.call("kc_kernel_info", 10, out, sm)
    assert out[0] > 0 and out[1] == 0 and out[3] > 0  # 无 spill(cost model 的可行性条件)



# ---------------------------------------------------------------- torsion_cse="auto"(2026-12-16,P1.3)
def _consts(tors_pts, tsh_pts):
    k = lambda pts: {"points": pts, "local_bytes": 0, "blocks_per_sm": 4}  # noqa: E731
    kern = {"kick_drift": k([[1, 3.0], [1000, 4.0]]), "kick": k([[1, 2.5], [1000, 3.0]])}  # VV 链(select 也评估)
    if tors_pts:
        kern["tors"] = k(tors_pts)
    if tsh_pts:
        kern["tsh"] = k(tsh_pts)
    return {"model": "piecewise_linear", "n_sm": 68, "t_launch_us": 2.0, "kernels": kern}


def test_auto_choice_follows_cost_model():
    """合成常数表:共享模板预测更慢时 auto = batch 计划,更快时 auto = 共享计划;选择、两种预测、理由写进 explain.cse.choice。"""
    spec, _ = _spec(_ops_c2_like())
    slow = _consts([[1, 5.0], [32, 7.0]], [[1, 8.0], [64, 9.0]])
    fast = _consts([[1, 5.0], [32, 7.0]], [[1, 3.0], [64, 4.0]])
    ra = _export(spec, torsion_cse="auto", cost_consts=slow)
    assert ra["launches"] == _export(spec, torsion_cse=False, cost_consts=slow)["launches"]
    (c,) = ra["explain"]["cse"]["choice"]
    assert (c["requested"], c["unique"], c["warps"], c["chosen"]) == (20, 8, 8, "kc_tpl_torsion_batch")
    assert c["options_us"]["kc_tpl_torsion_shared"] > c["options_us"]["kc_tpl_torsion_batch"] and "batch" in c["why"]
    assert "lowered" not in ra["explain"]["cse"]
    rf = _export(spec, torsion_cse="auto", cost_consts=fast)
    assert rf["launches"] == _export(spec, torsion_cse=True, cost_consts=fast)["launches"]
    assert rf["explain"]["cse"]["choice"][0]["chosen"] == "kc_tpl_torsion_shared"
    assert list(rf["explain"]["cse"]["lowered"].values()) == [{"kind": "torsion", "requested": 20, "unique": 8}]


def test_auto_without_calibration_falls_back_to_batch():
    spec, _ = _spec(_ops_c2_like())
    for consts in (None, _consts([[1, 5.0], [32, 7.0]], None)):
        r = _export(spec, torsion_cse="auto", cost_consts=consts)
        assert r["launches"] == _export(spec, torsion_cse=False, cost_consts=consts)["launches"]
        (c,) = r["explain"]["cse"]["choice"]
        assert c["chosen"] == "kc_tpl_torsion_batch" and c["options_us"] is None and "回退" in c["why"]


def test_shared_microbench(lib):
    import ctypes as C
    ms = C.c_double()
    lib.call("kc_microbench", 10, 8, 20, C.byref(ms))
    assert 0 < ms.value < 1.0


def test_uniform_partition_matches_original_search():
    """2026-12-16(P1.3):等规模成员的划分改按子组大小搜索后,与原来逐成员组合的搜索给出相同总预测与相同子组大小
    (随机常数表、2–14 个成员;原版在这个规模还算得动)。"""
    import random
    from kernelcraft.analysis import cost
    rnd = random.Random(20261216)
    for trial in range(40):
        tors = [[w, 5.0 + rnd.random() * w * rnd.choice([0.01, 0.1, 0.5])] for w in (1, 4, 16, 64)]
        consts = {"model": "piecewise_linear", "n_sm": 68, "t_launch_us": rnd.choice([0.5, 2.0, 5.0]),
                  "kernels": {"tors": {"points": tors, "local_bytes": 0, "blocks_per_sm": 4}}}
        model = cost.Model(consts)
        k = rnd.randint(3, 14)
        members = [f"op{j:02d}" for j in range(k)]
        sizes = {m: 1 for m in members}
        pu, tu, iu = cost._partition_uniform(model, "cv_torsion_bias", members, 1, 4)
        part, total, info = _original_partition(cost, model, members, sizes)
        assert abs(tu - total) <= 1e-12 * max(abs(total), 1.0), (trial, tu, total)
        assert sorted(len(g) for g in pu) == sorted(len(g) for g in part), (trial, pu, part)
        assert sorted(m for g in pu for m in g) == members


def _original_partition(cost, model, members, sizes, beam=4):
    """2026-12-16 之前 _partition 的逐成员组合搜索(逐字搬来,做对照)。"""
    typ = "cv_torsion_bias"

    def c(part):
        return sum(cost._best(cost._options(model, typ, [sizes[m] for m in g]))[1] for g in part)

    start = tuple(sorted((m,) for m in members))
    beam_states = [(c(start), start)]
    best = beam_states[0]
    while True:
        cand = {}
        for _c, part in beam_states:
            for i in range(len(part)):
                for j in range(i + 1, len(part)):
                    merged = tuple(sorted(part[:i] + part[i + 1:j] + part[j + 1:] + (tuple(sorted(part[i] + part[j])),)))
                    if merged not in cand:
                        cand[merged] = c(merged)
        if not cand:
            break
        nxt = sorted((cc, p) for p, cc in cand.items())[:beam]
        if nxt[0][0] >= best[0]:
            break
        best = nxt[0]
        beam_states = nxt
    return best[1], best[0], {}
