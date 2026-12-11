"""V1-1 验收:模板实例化 kernel 与 B1 unfused kernel 数值一致(docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4)。

比较的量:同一构型下一组同 type 算子的能量(kJ/mol)、record(cv_value)、累加后的力(kJ/mol/nm);
VV 逐元素段的 v_half(nm/ps)与 x_new(nm)。
- 能量、record、逐元素输出:公式与归约顺序逐字相同 → 要求逐位相等。
- 力:各算子贡献 atomicAdd 进同一 buffer,累加次序不同 → 相对容差,条目
  tolerance/kernelcraft-v1/base.json#template_vs_unfused_force(依据见该文件)。
需要 GPU。
"""
import ctypes as C

import numpy as np
import pytest

from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.lowering import templates as tpl
from kernelcraft.verification import systems
from kernelcraft.verification.cross_check import Pool
from kernelcraft.verification.tolerance import DEFAULT, Policy

try:
    LIB = bt.load()
except Exception as _e:  # noqa: BLE001
    pytest.skip(f"GPU kernel 不可用:{_e}", allow_module_level=True)

POL = Policy(DEFAULT.parents[1] / "kernelcraft-v1" / "base.json")
X = systems.X512
N = len(X)
BOX = np.array([3.6, 3.6, 3.6])
RNG = np.random.default_rng(11)


def _dist_params(k):
    out = []
    for c in range(k):
        i, j = (int(v) for v in RNG.choice(N, 2, replace=False))
        out.append({"i": i, "j": j, "k": float(5 + c), "d0": 0.3 + 0.05 * c})
    return out


def _contact_params(k):
    out = []
    for c in range(k):
        a0 = 40 * c
        out.append({"group_a": {"indices": list(range(a0, a0 + 8 + c))},
                    "group_b": {"indices": list(range(a0 + 4, a0 + 20))},  # 与 A 重叠 → 自对跳过
                    "r0": 0.5 + 0.02 * c, "p": 6 if c % 2 == 0 else 8,
                    "k": 1.0 + c, "c0": 2.0})
    return out


def _rel_force(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_python_table_matches_library():
    assert tpl.consistent_with(LIB)
    assert tpl.lookup("batch", "lj_cutoff") is None                 # 未实例化 → 回退 unfused
    assert tpl.lookup("chain", ("vv_x", "vv_v_half")) is None       # 次序不对 → 回退
    assert tpl.lookup("chain", ("vv_v_half", "vv_x")) == "kc_tpl_kick_drift"


@pytest.mark.parametrize("pbc", [True, False], ids=["pbc", "vac"])
def test_distance_batch_equals_unfused(pbc):
    ps = _dist_params(16)
    box = BOX if pbc else None
    with Pool(LIB) as dev:
        dx = dev(X)
        db = dev(bt.pack_box(box)).ptr if pbc else None
        # unfused:逐个 kc_cv_distance_bias
        fu = dev(nbytes=X.nbytes)
        LIB.call("kc_force_zero", fu.ptr, N)
        eu = [dev(nbytes=8) for _ in ps]
        cu = [dev(nbytes=8) for _ in ps]
        for p, e, c in zip(ps, eu, cu):
            LIB.call("kc_cv_distance_bias", dx.ptr, db, N, p["i"], p["j"], p["k"], p["d0"],
                     fu.ptr, e.ptr, c.ptr)
        # 模板:一次 launch
        ints, dbls = tpl.pack_distance(ps, range(len(ps)), range(len(ps)))
        ft = dev(nbytes=X.nbytes)
        LIB.call("kc_force_zero", ft.ptr, N)
        parts, cvs = dev(nbytes=8 * len(ps)), dev(nbytes=8 * len(ps))
        LIB.call("kc_tpl_distance_batch", dx.ptr, db, N, dev(ints).ptr, dev(dbls).ptr,
                 len(ps), ft.ptr, parts.ptr, cvs.ptr)
        LIB.call("kc_sync")
        e_u = np.array([e.get(np.float64, 1)[0] for e in eu])
        c_u = np.array([c.get(np.float64, 1)[0] for c in cu])
        assert np.array_equal(parts.get(np.float64, len(ps)), e_u)
        assert np.array_equal(cvs.get(np.float64, len(ps)), c_u)
        rel = _rel_force(ft.get(np.float64, X.shape), fu.get(np.float64, X.shape))
        assert POL.judge("template_vs_unfused_force", rel), rel


@pytest.mark.parametrize("pbc", [True, False], ids=["pbc", "vac"])
def test_contact_batch_equals_unfused(pbc):
    ps = _contact_params(8)
    box = BOX if pbc else None
    with Pool(LIB) as dev:
        dx = dev(X)
        db = dev(bt.pack_box(box)).ptr if pbc else None
        fu = dev(nbytes=X.nbytes)
        LIB.call("kc_force_zero", fu.ptr, N)
        eu, cu = [], []
        for p in ps:
            ga = np.asarray(p["group_a"]["indices"], dtype=np.int32)
            gb = np.asarray(p["group_b"]["indices"], dtype=np.int32)
            ss, e, c = dev(nbytes=8 * len(ga) * len(gb)), dev(nbytes=8), dev(nbytes=8)
            LIB.call("kc_cv_contact_bias", dx.ptr, db, dev(ga).ptr, len(ga), dev(gb).ptr,
                     len(gb), N, p["r0"], p["p"], p["k"], p["c0"], fu.ptr, ss.ptr, c.ptr, e.ptr)
            eu.append(e)
            cu.append(c)
        gidx, ints, dbls, s_tot, max_np = tpl.pack_contact(ps, range(len(ps)), range(len(ps)))
        ft = dev(nbytes=X.nbytes)
        LIB.call("kc_force_zero", ft.ptr, N)
        parts, cvs, s = dev(nbytes=8 * len(ps)), dev(nbytes=8 * len(ps)), dev(nbytes=8 * s_tot)
        LIB.call("kc_tpl_contact_batch", dx.ptr, db, N, dev(gidx).ptr, dev(ints).ptr,
                 dev(dbls).ptr, len(ps), max_np, ft.ptr, s.ptr, parts.ptr, cvs.ptr)
        LIB.call("kc_sync")
        assert np.array_equal(parts.get(np.float64, len(ps)),
                              np.array([e.get(np.float64, 1)[0] for e in eu]))
        assert np.array_equal(cvs.get(np.float64, len(ps)),
                              np.array([c.get(np.float64, 1)[0] for c in cu]))
        rel = _rel_force(ft.get(np.float64, X.shape), fu.get(np.float64, X.shape))
        assert POL.judge("template_vs_unfused_force", rel), rel


def test_chain_kick_drift_equals_unfused():
    v = RNG.normal(0, 1.0, size=X.shape)
    f = RNG.normal(0, 500.0, size=X.shape)
    inv_m = 1.0 / RNG.uniform(1.0, 40.0, size=N)
    dt = 0.002
    with Pool(LIB) as dev:
        dv, df, dm, dxx = dev(v), dev(f), dev(inv_m), dev(X)
        vh_u, x1_u = dev(nbytes=X.nbytes), dev(nbytes=X.nbytes)
        LIB.call("kc_vv_v_half", dv.ptr, df.ptr, dm.ptr, N, dt, vh_u.ptr)
        LIB.call("kc_vv_x", dxx.ptr, vh_u.ptr, N, dt, x1_u.ptr)
        vh_c, x1_c = dev(nbytes=X.nbytes), dev(nbytes=X.nbytes)
        LIB.call("kc_tpl_kick_drift", dv.ptr, df.ptr, dm.ptr, dxx.ptr, N, dt, vh_c.ptr, x1_c.ptr)
        vh_k, x1_d = dev(nbytes=X.nbytes), dev(nbytes=X.nbytes)
        LIB.call("kc_tpl_kick", dv.ptr, df.ptr, dm.ptr, N, dt, vh_k.ptr)
        LIB.call("kc_tpl_drift", dxx.ptr, vh_k.ptr, N, dt, x1_d.ptr)
        LIB.call("kc_sync")
        ref_vh, ref_x1 = vh_u.get(np.float64, X.shape), x1_u.get(np.float64, X.shape)
        for got in (vh_c, vh_k):
            assert np.array_equal(got.get(np.float64, X.shape), ref_vh)
        for got in (x1_c, x1_d):
            assert np.array_equal(got.get(np.float64, X.shape), ref_x1)


def test_template_alias_and_index_guards():
    with Pool(LIB) as dev:
        dx, vh = dev(X), dev(X)
        assert LIB.raw("kc_tpl_kick_drift", dx.ptr, dx.ptr, dx.ptr, dx.ptr, N, 0.002,
                       vh.ptr, dx.ptr) == bt.KC_ERR_ALIAS
        ints, dbls = tpl.pack_distance([{"i": 0, "j": N, "k": 1.0, "d0": 0.1}], [0], [0])
        f, parts, cvs = dev(nbytes=X.nbytes), dev(nbytes=8), dev(nbytes=8)
        LIB.call("kc_tpl_distance_batch", dx.ptr, None, N, dev(ints).ptr, dev(dbls).ptr, 1,
                 f.ptr, parts.ptr, cvs.ptr)
        assert LIB.raw("kc_sync") == bt.KC_ERR_INDEX
        assert LIB.raw("kc_sync") == bt.KC_OK
