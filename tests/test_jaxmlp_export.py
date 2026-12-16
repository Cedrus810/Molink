"""molink.jaxmlp 导出工具(构建期,CPU;docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 1)。

不依赖 deepmd:按边形式用一个解析可算的谐和对势,基本形式用一个带全局参数的弹簧。
运行:JAX_PLATFORMS=cpu openmm_dev/bin/python -m pytest tests/test_jaxmlp_export.py -q -p no:cacheprovider
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from molink.jaxmlp import export  # noqa: E402

K, R0 = 100.0, 0.1


class Harmonic:
    """按边形式:E = Σ_无序对 ½·K·(r − R0)²(每个无序对是两条有向边,各算一半)。"""
    rcut_nm = 0.5

    def type_index(self, symbols):
        bad = sorted({s for s in symbols if s not in ("O", "H")})
        if bad:
            raise ValueError(f"unknown element(s) {bad}")
        return [0 if s == "O" else 1 for s in symbols]

    def edge_energy(self, src, dst, vec_nm, mask, g):
        r = jnp.sqrt(jnp.sum(vec_nm * vec_nm, axis=1))  # 空槽由导出工具填成 (2·rcut, 0, 0),不会是 0
        return jnp.sum(jnp.where(mask, 0.25 * K * (r - R0) ** 2, 0.0))


class Spring:
    """基本形式:E = ½·k·|x0 − x1|²,k 是全局参数。"""
    globals = ["k"]

    def energy(self, pos, box, g):
        d = pos[0] - pos[1]
        return 0.5 * g[0] * jnp.sum(d * d)


def _run_edges(fn, pos, pairs, cap, box):
    n = len(pos)
    buf = np.zeros((cap, 2), np.int32)
    buf[:len(pairs)] = pairs
    counts = np.array([0, len(pairs), cap], np.int32)
    return jax.jit(fn)(pos.astype(np.float32), buf, counts, np.asarray(box, np.float64),
                       np.zeros((n, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))


def _harmonic_ref(pos32, pairs, box):
    """numpy 解析式(最小镜像)。与导出函数一样:坐标差在 float32 里减,之后用双精度。"""
    e, f = 0.0, np.zeros(pos32.shape)
    for i, j in pairs:
        d = (pos32[j] - pos32[i]).astype(np.float64)
        if box is not None:
            d -= np.round(d / np.diag(box)) * np.diag(box)
        r = np.linalg.norm(d)
        e += 0.5 * K * (r - R0) ** 2
        gvec = K * (r - R0) * d / r
        f[i] += gvec
        f[j] -= gvec
    return e, f


@pytest.mark.parametrize("cap2", [None, 15])
def test_edges_match_analytic(cap2):
    rng = np.random.default_rng(0)
    box = np.eye(3) * 1.0
    pos = rng.uniform(0, 1.0, (6, 3))
    m = Harmonic()
    fn, _spec = export.make_fn(m, 6, 15, True, cap2)
    pairs = export.brute_pairs(pos, box, m.rcut_nm)
    assert len(pairs) > 0
    f, e, flag = _run_edges(fn, pos, pairs, 15, box)
    # 参照用函数实际看到的 float32 坐标算,剩下的只是求和顺序与 float32 输出的舍入
    e_ref, f_ref = _harmonic_ref(pos.astype(np.float32), pairs, box)
    assert abs(float(e[0]) - e_ref) <= 1e-12 * max(1.0, abs(e_ref))
    assert np.abs(np.asarray(f, np.float64) - f_ref).max() <= 2.0 ** -23 * max(1.0, np.abs(f_ref).max())
    assert int(flag[0]) == 0


def test_masked_slots_finite():
    """空槽远多于有效对:力必须有限(导出工具给空槽填安全值,模型不用自己防 r = 0)。"""
    m = Harmonic()
    fn, _ = export.make_fn(m, 2, 64, False, None)
    f, e, _ = _run_edges(fn, np.array([[0.0, 0, 0], [0.12, 0, 0]]), np.array([[0, 1]]), 64, np.eye(3))
    assert np.isfinite(np.asarray(f)).all() and np.isfinite(float(e[0]))
    x = float(np.float32(0.12))  # 函数看到的是 float32 坐标
    assert abs(float(e[0]) - 0.5 * K * (x - R0) ** 2) <= 1e-12


def test_overflow_flag():
    m = Harmonic()
    fn, _ = export.make_fn(m, 6, 15, False, 2)
    pos = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0.1, 0.1, 0], [0.1, 0, 0.1]], float)
    pairs = export.brute_pairs(pos, None, m.rcut_nm)
    assert len(pairs) > 2
    _f, _e, flag = _run_edges(fn, pos, pairs, 15, np.eye(3))
    assert int(flag[0]) == 1


def test_unknown_element_rejected():
    with pytest.raises(ValueError, match="Xe"):
        Harmonic().type_index(["O", "Xe"])


def test_positions_form_with_global():
    fn, spec = export.make_fn_positions(Spring(), 2, 1)
    assert len(spec) == 6
    pos = np.array([[0.0, 0, 0], [0.3, 0, 0]])
    for k in (100.0, 250.0):  # 换参数不重新导出
        f, e, flag = jax.jit(fn)(pos.astype(np.float32), np.eye(3), np.array([k]),
                                 np.zeros((2, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
        x = float(np.float32(0.3))
        assert float(e[0]) == pytest.approx(0.5 * k * x * x, rel=1e-12)
        assert float(np.asarray(f)[0, 0]) == pytest.approx(k * x, rel=1e-6)
        assert int(flag[0]) == 0


def test_signatures():
    """按边、无全局参数时与旧 jax_dpa4 的签名逐字相同(7 个输入);其余形式各自不同。"""
    m = Harmonic()
    _fn, spec = export.make_fn(m, 2, 4, False, None)
    assert len(spec) == 7
    assert export.signature("edges", 0) == ("pos f32[N,3], pairs i32[C,2], counts i32[3], box f64[3,3], "
                                            "forces f32[N,3]->0, energy f64[1]->1, flag i32[1]->2")
    sigs = {export.signature(f, g) for f in ("edges", "positions") for g in (0, 2)}
    assert len(sigs) == 4


def test_shared_edges_match_compact():
    """共享边形式(2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §8):边表与边数从输入来(edge_builder 产出,顺序同 select),
    能量函数同按边压实路径,所以同一组边下力、能量与压实形式逐位相同;边数超出 E 的标记进 flag。"""
    rng = np.random.default_rng(1)
    box = np.eye(3) * 1.0
    pos = rng.uniform(0, 1.0, (6, 3))
    m = Harmonic()
    pairs = export.brute_pairs(pos, box, m.rcut_nm)
    cap2 = 15
    fc, ec, _ = _run_edges(export.make_fn(m, 6, 15, True, cap2)[0], pos, pairs, 15, box)
    fn, spec = export.make_fn(m, 6, None, True, cap2, shared=True)
    assert len(spec) == 7 and spec[1].shape == (cap2, 2) and spec[2].shape == (2,)
    edges = np.zeros((cap2, 2), np.int32)
    edges[:len(pairs)] = pairs
    run = jax.jit(fn)
    fs, es, flag = run(pos.astype(np.float32), edges, np.array([len(pairs), 0], np.int32), box,
                       np.zeros((6, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    assert np.array_equal(np.asarray(fs), np.asarray(fc)) and float(es[0]) == float(ec[0]) and int(flag[0]) == 0
    _f, _e, flag = run(pos.astype(np.float32), edges, np.array([len(pairs), 1], np.int32), box,
                       np.zeros((6, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    assert int(flag[0]) == 1
    assert export.signature("shared_edges", 0) == ("pos f32[N,3], edges i32[E,2], ecount i32[2], box f64[3,3], "
                                                   "forces f32[N,3]->0, energy f64[1]->1, flag i32[1]->2")


def test_shared_vec_gradient_matches_compact():
    """共享边向量形式(2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §10):模型只输出 ∂E/∂vec;按 F_i += g、F_j −= g 汇总后,
    与按边压实形式(JAX 对坐标求导)的力在 float64 舍入内相同,能量逐位相同。"""
    rng = np.random.default_rng(2)
    box = np.eye(3) * 1.0
    pos = rng.uniform(0, 1.0, (6, 3))
    m = Harmonic()
    pairs = export.brute_pairs(pos, box, m.rcut_nm)
    cap2 = 15
    fc, ec, _ = _run_edges(export.make_fn(m, 6, 15, True, cap2)[0], pos, pairs, 15, box)
    fn, spec = export.make_fn(m, 6, None, True, cap2, vec_in=True)
    assert len(spec) == 7 and spec[2].shape == (cap2, 3)
    k = len(pairs)
    buf = np.zeros((cap2, 2), np.int32)
    buf[:k] = pairs
    p32 = pos.astype(np.float32)
    d = (p32[buf[:, 1]] - p32[buf[:, 0]]).astype(np.float64)
    d -= np.round(d / np.diag(box)) * np.diag(box)
    d[k:] = 0.0
    f0, e, flag, gv = jax.jit(fn)(buf, np.array([k, 0], np.int32), d, np.zeros((6, 3), np.float32), np.zeros(1),
                                  np.zeros(1, np.int32), np.zeros((cap2, 3)))
    assert np.all(np.asarray(f0) == 0) and int(flag[0]) == 0
    f = np.zeros((6, 3))
    np.add.at(f, pairs[:, 0], np.asarray(gv)[:k])
    np.add.at(f, pairs[:, 1], -np.asarray(gv)[:k])
    assert float(e[0]) == float(ec[0])
    assert np.abs(f - np.asarray(fc, np.float64)).max() <= 2.0 ** -23 * max(1.0, np.abs(f).max())
    assert export.signature("shared_vec", 0).endswith("gvec f64[E,3]->3")
