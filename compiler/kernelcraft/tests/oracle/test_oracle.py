"""批次 3 · CPU float64 oracle 单算子数值测试(03 批次 3;04 §1 数值差分、§2.1)。

三条独立检查,咬住 05 §3 的钉死形式:
1. 手算值:两粒子构型下,能量/力/record 与按 05 §3 公式手算的数一致。
2. F = −∇U:能量函数做 complex-step 求导(∂U/∂x ≈ Im U(x + ih)/h),
   与 oracle 的解析力比。complex-step 没有相减抵消,h = 1e-20 时截断误差
   O(h²·U''') ≈ 0,剩下的只是两边各自的 float64 舍入。
3. 物理不变性:平移不变 → ΣF = 0;PBC 下某粒子平移一个盒向量,U 与 F 不变。

容差依据(全局规则 §8.2;比较的都是同一物理量,量纲见各断言):
- 舍入噪声估计:float64 ε = 2.2e-16;单个分量是 ≤ 几十项之和,累积舍入
  ≤ 项数 × ε × 最大项 ≈ 1e-14 × 量级。
- 选用相对容差 1e-10(力:相对 max|F|;能量/record:相对自身),是噪声估计
  的 ~10⁴ 倍,不会因舍入误报;公式错误(漏因子、错符号、错指数)是 O(1)
  相对误差,远大于 1e-10,一定能抓到。
- RMSD 零点:残差来自 SVD/旋转的舍入,≈ ε × 坐标量级(~2 nm)≈ 1e-15 nm;
  容差 1e-11 nm。
适用范围:本文件的小体系(≤ 27 粒子、无近零距离);换体系须重估。
"""
import math

import numpy as np
import pytest

from kernelcraft.operators import oracle
from kernelcraft.operators.oracle.rmsd import kabsch_rmsd

RTOL = 1e-10
H_CS = 1e-20

BOX = [2.4, 2.4, 2.4]


def _system():
    """27 粒子:3×3×3 网格,间距 0.8 nm,固定种子抖动 ±0.1 nm(最近距离 ≥ 0.6 nm)。"""
    rng = np.random.default_rng(20261113)
    g = np.arange(3) * 0.8
    x = np.array([[a, b, c] for a in g for b in g for c in g], dtype=np.float64)
    return x + rng.uniform(-0.1, 0.1, size=x.shape)


# 0–2 沿 x 方向:0 在 x≈0、2 在 x≈1.6,最小镜像距离 ≈ 0.8(跨边界键)
BONDS = [[0, 9], [9, 18], [0, 18], [1, 2], [13, 14]]

CASES = {
    "harmonic_bond": {"k": 2500.0, "r0": 0.8},
    "lj_cutoff": {"epsilon": 0.35, "sigma": 0.32, "cutoff": 1.1},
    "cv_distance_bias": {"i": 0, "j": 13, "k": 100.0, "d0": 0.4},
    "cv_contact_bias": {"group_a": {"indices": [0, 1, 2, 3]},
                        "group_b": {"indices": [3, 4, 5, 13]},  # 3 在两组:自对须跳过
                        "r0": 0.9, "p": 6, "k": 10.0, "c0": 1.0},
}


def _complex_step_grad(op_type, params, x, box, bonds):
    grad = np.zeros_like(x)
    for a in range(x.shape[0]):
        for k in range(3):
            xc = x.astype(np.complex128)
            xc[a, k] += 1j * H_CS
            u = oracle.energy_only(op_type, params, xc, box=box, bonds=bonds)
            grad[a, k] = np.imag(u) / H_CS
    return grad


# ---------------------------------------------------------------- 2. F = −∇U

@pytest.mark.parametrize("pbc", [True, False], ids=["pbc", "vacuum"])
@pytest.mark.parametrize("op_type", sorted(CASES))
def test_force_is_negative_gradient(op_type, pbc):
    x = _system()
    box = BOX if pbc else None
    out = oracle.evaluate(op_type, CASES[op_type], x, box=box, bonds=BONDS)
    grad = _complex_step_grad(op_type, CASES[op_type], x, box, BONDS)
    f = out["forces"]
    scale = np.max(np.abs(f))
    assert scale > 0.0, "构型使力恒零,检查无效"
    assert np.max(np.abs(f + grad)) <= RTOL * scale
    # 能量两条路径(energy_only 与 evaluate)一致
    u = oracle.energy_only(op_type, CASES[op_type], x, box=box, bonds=BONDS)
    assert math.isclose(out["energy"], float(np.real(u)), rel_tol=RTOL)


# ---------------------------------------------------------------- 3. 不变性

@pytest.mark.parametrize("op_type", sorted(CASES))
def test_newton_third_law(op_type):
    f = oracle.evaluate(op_type, CASES[op_type], _system(), box=BOX,
                        bonds=BONDS)["forces"]
    assert np.max(np.abs(f.sum(axis=0))) <= RTOL * np.abs(f).sum()


@pytest.mark.parametrize("op_type", sorted(CASES))
def test_pbc_image_invariance(op_type):
    x = _system()
    ref = oracle.evaluate(op_type, CASES[op_type], x, box=BOX, bonds=BONDS)
    y = x.copy()
    y[0] += np.array(BOX) * np.array([1.0, -1.0, 2.0])  # 0 号移到另一个镜像
    y[13] -= np.array(BOX) * np.array([0.0, 1.0, 0.0])
    out = oracle.evaluate(op_type, CASES[op_type], y, box=BOX, bonds=BONDS)
    assert math.isclose(out["energy"], ref["energy"], rel_tol=RTOL, abs_tol=1e-300)
    assert np.max(np.abs(out["forces"] - ref["forces"])) <= \
        RTOL * np.max(np.abs(ref["forces"]))


# ---------------------------------------------------------------- 1. 手算值

def _two(r, axis=0):
    x = np.zeros((2, 3))
    x[1, axis] = r
    return x


def test_hand_harmonic_bond():
    # U = ½·2500·(0.2 − 0.152)² = 2.88;|F| = 2500·0.048 = 120,拉向对方
    out = oracle.evaluate("harmonic_bond", {"k": 2500.0, "r0": 0.152}, _two(0.2),
                          bonds=[[0, 1]])
    assert math.isclose(out["energy"], 2.88, rel_tol=1e-12)
    assert np.allclose(out["forces"], [[120.0, 0, 0], [-120.0, 0, 0]],
                       rtol=1e-12, atol=0)


def test_hand_lj_cutoff():
    p = {"epsilon": 0.35, "sigma": 0.32, "cutoff": 0.9}
    # r = σ:U = 0;F = 24ε/σ·(2 − 1) = 26.25,沿 x0 − x1 = −x̂ → 0 号受 −x 方向推力
    out = oracle.evaluate("lj_cutoff", p, _two(0.32))
    assert abs(out["energy"]) <= 1e-15
    assert np.allclose(out["forces"], [[-26.25, 0, 0], [26.25, 0, 0]], rtol=1e-12, atol=0)
    # r = 2^(1/6)σ:U = −ε,F = 0
    rmin = 2.0 ** (1.0 / 6.0) * 0.32
    out = oracle.evaluate("lj_cutoff", p, _two(rmin))
    assert math.isclose(out["energy"], -0.35, rel_tol=1e-12)
    assert np.max(np.abs(out["forces"])) <= 1e-12 * 26.25
    # r > cutoff:plain truncation,U = 0、F = 0(无 shift)
    out = oracle.evaluate("lj_cutoff", p, _two(0.95))
    assert out["energy"] == 0.0 and not out["forces"].any()
    # r 刚好小于 cutoff:未 shift 的原值(4ε[(σ/r)^12 − (σ/r)^6] ≠ 0)
    r = 0.89
    sr6 = (0.32 / r) ** 6
    out = oracle.evaluate("lj_cutoff", p, _two(r))
    assert math.isclose(out["energy"], 4 * 0.35 * (sr6 * sr6 - sr6), rel_tol=1e-12)
    # 1-2 排除:键合对不计 LJ
    out = oracle.evaluate("lj_cutoff", p, _two(0.32), bonds=[[1, 0]])
    assert out["energy"] == 0.0 and not out["forces"].any()


def test_hand_cv_distance():
    # d = 0.5,U = ½·100·0.1² = 0.5;|F| = 10,拉近;record = d
    out = oracle.evaluate("cv_distance_bias", {"i": 0, "j": 1, "k": 100.0, "d0": 0.4},
                          _two(0.5, axis=2))
    assert math.isclose(out["energy"], 0.5, rel_tol=1e-12)
    assert math.isclose(out["records"]["cv_value"], 0.5, rel_tol=1e-15)
    assert np.allclose(out["forces"], [[0, 0, 10.0], [0, 0, -10.0]], rtol=1e-12, atol=0)


def test_hand_cv_contact():
    # 单对 r = r0:s = ½,C = ½;U = ½·10·(½ − 1)² = 1.25
    # s'(r0) = −p/(4 r0) = −3;F_0 = −k(C − c0)·s'·(x0 − x1)/r = −15·(−x̂) = +15 x̂
    p = {"group_a": {"indices": [0]}, "group_b": {"indices": [1]},
         "r0": 0.5, "p": 6, "k": 10.0, "c0": 1.0}
    out = oracle.evaluate("cv_contact_bias", p, _two(0.5))
    assert math.isclose(out["records"]["cv_value"], 0.5, rel_tol=1e-15)
    assert math.isclose(out["energy"], 1.25, rel_tol=1e-12)
    assert np.allclose(out["forces"], [[15.0, 0, 0], [-15.0, 0, 0]], rtol=1e-12, atol=0)


def test_contact_self_pair_skipped():
    """组重叠:a == b 自对跳过(r = 0 不进求和),C 只含真实对。"""
    p = {"group_a": {"indices": [0, 1]}, "group_b": {"indices": [1]},
         "r0": 0.5, "p": 6, "k": 10.0, "c0": 1.0}
    out = oracle.evaluate("cv_contact_bias", p, _two(0.5))
    assert math.isclose(out["records"]["cv_value"], 0.5, rel_tol=1e-15)
    assert np.isfinite(out["forces"]).all()


def test_pbc_bond_across_boundary():
    """跨盒边界的键:最小镜像距离与盒内等价构型相同。"""
    k = {"k": 2500.0, "r0": 0.152}
    across = np.array([[0.05, 0, 0], [2.35, 0, 0]])   # 直线距 2.3,镜像 0.1
    inside = np.array([[0.05, 0, 0], [-0.05, 0, 0]])
    a = oracle.evaluate("harmonic_bond", k, across, box=BOX, bonds=[[0, 1]])
    b = oracle.evaluate("harmonic_bond", k, inside, box=BOX, bonds=[[0, 1]])
    assert math.isclose(a["energy"], b["energy"], rel_tol=1e-12)
    assert np.allclose(a["forces"], b["forces"], rtol=1e-12, atol=0)


# ---------------------------------------------------------------- RMSD

def _rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k


def _rmsd_closed_form(x, y):
    """Kabsch 奇异值闭式:M·RMSD² = Σ|x̃|² + Σ|ỹ|² − 2(σ1 + σ2 + s·σ3)。
    与 oracle 的"显式求旋转再算残差"是两条独立路径。"""
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(xc.T @ yc)
    sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    m2 = (xc ** 2).sum() + (yc ** 2).sum() - 2 * (s[0] + s[1] + sign * s[2])
    return math.sqrt(max(m2, 0.0) / len(x))


def test_rmsd_rigid_motion_is_zero():
    x = _system()[:8]
    y = x @ _rot([1, 2, 3], 0.7).T + np.array([0.3, -1.1, 2.0])
    out = oracle.evaluate("rmsd_observer",
                          {"group": {"indices": list(range(8))}, "ref_file": y}, x)
    assert out["energy"] is None and out["forces"] is None
    assert out["records"]["rmsd"] <= 1e-11


def test_rmsd_mirror_not_zero_matches_closed_form():
    """镜像不是真转动:RMSD > 0,且与奇异值闭式一致(det 修正生效)。"""
    x = _system()[:8]
    y = x * np.array([-1.0, 1.0, 1.0])
    r = kabsch_rmsd(x, y)
    assert r > 1e-3
    assert math.isclose(r, _rmsd_closed_form(x, y), rel_tol=RTOL)


def test_rmsd_perturbed_matches_closed_form():
    rng = np.random.default_rng(7)
    x = _system()[:10]
    y = x @ _rot([0, 1, 1], -1.2).T + rng.normal(0, 0.05, size=x.shape)
    assert math.isclose(kabsch_rmsd(x, y), _rmsd_closed_form(x, y), rel_tol=RTOL)


# ---------------------------------------------------------------- 入口

def test_records_and_unknown_type():
    x = _system()
    assert set(oracle.evaluate("cv_distance_bias", CASES["cv_distance_bias"], x,
                               box=BOX)["records"]) == {"cv_value"}
    assert oracle.evaluate("lj_cutoff", CASES["lj_cutoff"], x, box=BOX)["records"] == {}
    with pytest.raises(ValueError):
        oracle.evaluate("force_zero", {}, x)
