"""批次 3 · GPU kernel 单算子数值 + 负向测试(03 批次 3 验收;04 §1/§2.1)。

需要 GPU 与已构建的本架构 .so(compiler/kernelcraft/tools/build_cuda.sh);
没有则整个模块 skip(登录节点/无卡机器照常跑其余测试)。

比较的量:同一构型、同一参数下,GPU kernel 与 CPU float64 oracle 的
能量(kJ/mol)、力(kJ/mol/nm)、record(nm 或无量纲)。oracle 自身已由
tests/oracle 的手算值与 complex-step 锁定(三方咬合的另两方)。

容差依据(全局规则 §8.2):两边都是 float64、同一公式,差别只来自求和顺序
(GPU 的 atomicAdd/树形归约 vs numpy 求和)和 FMA 收缩。单个分量是
≤ 数百项之和,舍入差 ≤ 项数 × ε × 最大项 ≈ 1e-13 相对量级(N=512 的 LJ
每粒子 ~100 项)。容差取相对 1e-10:比该估计大 ~10³ 倍,不会因舍入误报;
公式/索引/符号错误是 O(1) 相对误差,一定能抓到。实测值见 RESULTS(本批次
交付报告)。适用:本文件体系(≤ 512 粒子、无近零距离);换体系须重估。
"""
import ctypes as C
import math

import numpy as np
import pytest

from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.verification import cross_check as cc

try:
    LIB = bt.load()
except Exception as _e:  # noqa: BLE001 — 无 GPU/未构建:整模块跳过
    pytest.skip(f"GPU kernel 不可用:{_e}", allow_module_level=True)

RTOL = 1e-10

BOX27 = [2.4, 2.4, 2.4]
BOX512 = [3.6, 3.6, 3.6]


def _grid(m, spacing, jitter, seed):
    rng = np.random.default_rng(seed)
    g = np.arange(m) * spacing
    x = np.array([[a, b, c] for a in g for b in g for c in g], dtype=np.float64)
    return x + rng.uniform(-jitter, jitter, size=x.shape)


X27 = _grid(3, 0.8, 0.1, 20261113)
X512 = _grid(8, 0.45, 0.05, 512)
B27 = [[0, 9], [9, 18], [0, 18], [1, 2], [13, 14]]
B512 = [[i, i + 1] for i in range(0, 510, 2)]  # 255 个键

CASES = [
    ("harmonic_bond", {"k": 2500.0, "r0": 0.8}, X27, BOX27, B27),
    ("lj_cutoff", {"epsilon": 0.35, "sigma": 0.32, "cutoff": 1.1}, X27, BOX27, B27),
    ("cv_distance_bias", {"i": 0, "j": 13, "k": 100.0, "d0": 0.4}, X27, BOX27, B27),
    ("cv_contact_bias", {"group_a": {"indices": [0, 1, 2, 3]},
                         "group_b": {"indices": [3, 4, 5, 13]},
                         "r0": 0.9, "p": 6, "k": 10.0, "c0": 1.0}, X27, BOX27, B27),
    ("harmonic_bond", {"k": 2500.0, "r0": 0.45}, X512, BOX512, B512),
    ("lj_cutoff", {"epsilon": 0.35, "sigma": 0.32, "cutoff": 1.2}, X512, BOX512, B512),
    ("cv_contact_bias", {"group_a": {"indices": list(range(0, 64))},
                         "group_b": {"indices": list(range(32, 160))},
                         "r0": 0.6, "p": 8, "k": 5.0, "c0": 50.0}, X512, BOX512, B512),
]


@pytest.mark.parametrize("pbc", [True, False], ids=["pbc", "vacuum"])
@pytest.mark.parametrize("case", CASES, ids=[f"{c[0]}-N{len(c[2])}" for c in CASES])
def test_kernel_matches_oracle(case, pbc):
    op_type, params, x, box, bonds = case
    rel = cc.compare(LIB, op_type, params, x, box=box if pbc else None, bonds=bonds)
    assert rel, "无可比较量"
    for k, v in rel.items():
        assert v <= RTOL, (op_type, k, v)


def _rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k


@pytest.mark.parametrize("m", [8, 300])
def test_rmsd_matches_oracle(m):
    rng = np.random.default_rng(m)
    group = list(range(m))
    ref = X512[:m] @ _rot([1, -2, 0.5], 0.9).T + rng.normal(0, 0.05, size=(m, 3))
    p = {"group": {"indices": group}, "ref_file": ref}
    rel = cc.compare(LIB, "rmsd_observer", p, X512)
    assert rel["rmsd"] <= RTOL


def test_rmsd_rigid_and_mirror():
    x = X27[:10]
    rigid = x @ _rot([1, 2, 3], 0.7).T + np.array([0.3, -1.1, 2.0])
    mirror = x * np.array([-1.0, 1.0, 1.0])
    g = {"indices": list(range(10))}
    r0 = cc.gpu_evaluate(LIB, "rmsd_observer", {"group": g, "ref_file": rigid}, x)
    # 刚体运动:残差只剩旋转矩阵的舍入,≈ ε × 坐标量级(~2 nm)≈ 1e-15 nm
    assert r0["records"]["rmsd"] <= 1e-11
    rel = cc.compare(LIB, "rmsd_observer", {"group": g, "ref_file": mirror}, x)
    assert rel["rmsd"] <= RTOL  # 镜像不是真转动:须与 oracle(det 修正)一致


def test_vv_segments_match_formula():
    n = len(X512)
    rng = np.random.default_rng(3)
    x, v = X512, rng.normal(0, 1.0, size=(n, 3))
    f, f1 = rng.normal(0, 500.0, size=(n, 3)), rng.normal(0, 500.0, size=(n, 3))
    inv_m = 1.0 / rng.uniform(1.0, 40.0, size=n)
    dt = 0.002
    vh_ref = v + 0.5 * dt * f * inv_m[:, None]
    x1_ref = x + dt * vh_ref
    v1_ref = vh_ref + 0.5 * dt * f1 * inv_m[:, None]
    with cc.Pool(LIB) as dev:
        dv, df, df1, dm, dx = dev(v), dev(f), dev(f1), dev(inv_m), dev(x)
        dvh, dx1, dv1 = (dev(nbytes=x.nbytes) for _ in range(3))
        LIB.call("kc_vv_v_half", dv.ptr, df.ptr, dm.ptr, n, dt, dvh.ptr)
        LIB.call("kc_vv_x", dx.ptr, dvh.ptr, n, dt, dx1.ptr)
        LIB.call("kc_vv_v_half2", dvh.ptr, df1.ptr, dm.ptr, n, dt, dv1.ptr)
        LIB.call("kc_sync")
        got = [d.get(np.float64, x.shape) for d in (dvh, dx1, dv1)]
    # 单步 a + b·c:FMA 收缩与否只差 1 ulp 量级;容差 1e-14 × 量级(~50 倍余量)
    for g, r, scale in zip(got, (vh_ref, x1_ref, v1_ref),
                           (np.abs(v).max() + 1, np.abs(x).max(), np.abs(v).max() + 1)):
        assert np.max(np.abs(g - r)) <= 1e-14 * scale


def test_energy_deterministic_run_to_run():
    """SS-5:能量 split_reduce 固定顺序 → 重复运行逐位相同(力用 atomic,不宣称)。"""
    p = {"epsilon": 0.35, "sigma": 0.32, "cutoff": 1.2}
    es = {cc.gpu_evaluate(LIB, "lj_cutoff", p, X512, box=BOX512, bonds=B512)["energy"]
          for _ in range(5)}
    assert len(es) == 1


# ---------------------------------------------------------------- 负向(越界/别名)

def test_index_out_of_range_caught_at_sync():
    with cc.Pool(LIB) as dev:
        x = dev(X27)
        f = dev(nbytes=X27.nbytes)
        es, e = dev(nbytes=16), dev(nbytes=8)
        bad = dev(np.array([[0, 1], [2, 27]], dtype=np.int32))  # 27 越界(N = 27)
        LIB.call("kc_force_zero", f.ptr, 27)
        LIB.call("kc_harmonic_bond", x.ptr, None, bad.ptr, 2, 27, 1.0, 0.1,
                 f.ptr, es.ptr, e.ptr)
        assert LIB.raw("kc_sync") == bt.KC_ERR_INDEX
        assert "越界" in LIB.last_error()
        assert LIB.raw("kc_sync") == bt.KC_OK  # 守卫标志已清零,后续不受污染


def test_alias_rejected_before_launch():
    n = len(X27)
    with cc.Pool(LIB) as dev:
        x, vh = dev(X27), dev(X27)
        assert LIB.raw("kc_vv_x", x.ptr, vh.ptr, n, 0.002, x.ptr) == bt.KC_ERR_ALIAS
        es, e = dev(nbytes=8 * n), dev(nbytes=8)
        ptr, idx = cc.exclusion_csr(n, [])
        assert LIB.raw("kc_lj_cutoff", x.ptr, None, dev(ptr).ptr, dev(idx).ptr, n,
                       0.35, 0.32, 1.1, x.ptr, es.ptr, e.ptr) == bt.KC_ERR_ALIAS
        # 部分重叠同样拒(区间判定,不只是指针相等)
        shifted = C.c_void_p(x.ptr.value + 8)
        assert LIB.raw("kc_vv_x", x.ptr, vh.ptr, n, 0.002, shifted) == bt.KC_ERR_ALIAS
        assert LIB.raw("kc_sync") == bt.KC_OK


def test_loader_refuses_wrong_arch():
    other = next(a for a in bt.ARCHS if a != LIB.arch)
    with pytest.raises(RuntimeError, match="设备是"):
        bt.load(other)
