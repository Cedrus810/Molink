"""molink.jaxmlp 导出工具(构建期,CPU;docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 1)。

不依赖 deepmd:按边形式用一个解析可算的谐和对势,基本形式用一个带全局参数的弹簧。
运行:JAX_PLATFORMS=cpu openmm_dev/bin/python -m pytest tests/test_jaxmlp_export.py -q -p no:cacheprovider
"""
import json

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


def test_superset_edge_list_matches_own_selection():
    """不同 cutoff 共用一张边表(2026-12-22,docs/MODULE_DATAFLOW_DESIGN.md §12):边表按更大的 cutoff 建,模型在图里自己挑边。
    能量与梯度和"边表恰好按本模型 cutoff 建"逐位相同;没挑中的边梯度为 0;本模型的边超过自己的容量时置溢出标记。"""
    rng = np.random.default_rng(4)
    n, box = 12, np.eye(3) * 1.2
    pos = rng.uniform(0, 1.2, (n, 3)).astype(np.float32)
    m = Harmonic()
    big = export.brute_pairs(pos.astype(np.float64), box, 1.5 * m.rcut_nm)

    def vec(pairs, size):
        buf = np.zeros((size, 2), np.int32)
        buf[:len(pairs)] = pairs
        d = (pos[buf[:, 1]] - pos[buf[:, 0]]).astype(np.float64)
        d -= np.round(d / 1.2) * 1.2
        d[len(pairs):] = 0.0
        return buf, d
    S, C2 = 80, 40
    bufS, dS = vec(big, S)
    keep = np.nonzero((np.linalg.norm(dS, axis=1) < m.rcut_nm) & (np.arange(S) < len(big)))[0]
    assert 0 < len(keep) < len(big) <= S and len(keep) <= C2
    buf2, d2 = vec(big[keep], C2)
    tail = (np.zeros((n, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))

    own = export.make_fn(m, n, None, True, C2, vec_in=True)[0]
    sup, spec = export.make_fn(m, n, None, True, C2, vec_in=True, superset=S)
    assert spec[0].shape == (S, 2) and spec[2].shape == spec[-1].shape == (S, 3)
    _, e0, _, g0 = jax.jit(own)(buf2, np.array([len(keep), 0], np.int32), d2, *tail, np.zeros((C2, 3)))
    _, e1, flag, g1 = jax.jit(sup)(bufS, np.array([len(big), 0], np.int32), dS, *tail, np.zeros((S, 3)))
    g0, g1 = np.asarray(g0), np.asarray(g1)
    assert float(e0[0]) == float(e1[0]) and int(flag[0]) == 0
    assert np.array_equal(g1[keep], g0[:len(keep)])
    assert not np.any(np.delete(g1, keep, axis=0))

    own = export.make_fn(m, n, None, True, C2, shared=True)[0]
    sup = export.make_fn(m, n, None, True, C2, shared=True, superset=S)[0]
    f0, e0, _ = jax.jit(own)(pos, buf2, np.array([len(keep), 0], np.int32), box, *tail)
    f1, e1, flag = jax.jit(sup)(pos, bufS, np.array([len(big), 0], np.int32), box, *tail)
    assert np.array_equal(f0, f1) and float(e0[0]) == float(e1[0]) and int(flag[0]) == 0

    small = len(keep) - 1
    sup = export.make_fn(m, n, None, True, small, vec_in=True, superset=S)[0]
    assert int(jax.jit(sup)(bufS, np.array([len(big), 0], np.int32), dS, *tail, np.zeros((S, 3)))[2][0]) == 1


# ---- 2026-12-22:维里与每原子能量(--quantities)

class HarmonicAtoms(Harmonic):
    def edge_energy_atoms(self, src, dst, vec_nm, mask, g):
        r = jnp.sqrt(jnp.sum(vec_nm * vec_nm, axis=1))
        half = jnp.where(mask, 0.25 * K * (r - R0) ** 2, 0.0)
        return jnp.sum(half), jnp.zeros(N_Q).at[dst].add(half)


class BoxSpring:
    """基本形式,能量显含盒:E = g·|(s0 − s1)·h|² + tr(h),s 是分数坐标。"""
    globals = ["k"]

    def energy(self, pos, box, g):
        d = pos[0] - pos[1]
        return g[0] * jnp.sum(d * d) + jnp.trace(box)

    def energy_atoms(self, pos, box, g):
        e = self.energy(pos, box, g)
        return e, jnp.array([0.25, 0.75, 0.0, 0.0]) * e


N_Q = 10
Q = ("virial", "atom_energies")


@pytest.mark.parametrize("box", [np.diag([1.6, 1.7, 1.8]), np.array([[1.6, 0, 0], [0.3, 1.7, 0], [-0.2, 0.4, 1.8]])], ids=["rect", "tri"])
def test_quantities_in_every_edge_form(box):
    """维里 = 分数坐标固定时 E 对盒矢量的五点差分;三种按边形式一致;能量与力和不带附加量时逐位相同。"""
    rng = np.random.default_rng(4)
    s = rng.random((N_Q, 3))
    m, cap, c2 = HarmonicAtoms(), 60, 45

    def run(form, h, quantities):
        pos = s @ h
        pairs = export.brute_pairs(pos, h, m.rcut_nm)
        k = len(pairs)
        buf = np.zeros((cap if form == "edges" else c2, 2), np.int32)
        buf[:k] = pairs
        p32 = pos.astype(np.float32)
        tail = [np.zeros((N_Q, 3), np.float32), np.zeros(1), np.zeros(1, np.int32)]
        qt = [np.zeros({"virial": 9, "atom_energies": N_Q}[q]) for q in quantities]
        if form == "edges":
            fn, spec = export.make_fn(m, N_Q, cap, True, c2, quantities=quantities)
            args = [p32, buf, np.array([0, k, cap], np.int32), h] + tail
        elif form == "shared_edges":
            fn, spec = export.make_fn(m, N_Q, None, True, c2, shared=True, quantities=quantities)
            args = [p32, buf, np.array([k, 0], np.int32), h] + tail
        else:
            fn, spec = export.make_fn(m, N_Q, None, True, c2, vec_in=True, quantities=quantities)
            d = (p32[buf[:, 1]] - p32[buf[:, 0]]).astype(float)
            f = d @ np.linalg.inv(h)
            d = (f - np.round(f)) @ h
            args = [buf, np.array([k, 0], np.int32), d] + ([h] if "virial" in quantities else []) + tail + [np.zeros((c2, 3))]
        args += qt
        assert [(tuple(x.shape), x.dtype) for x in spec] == [(np.shape(x), np.asarray(x).dtype) for x in args]
        return [np.asarray(x) for x in jax.jit(fn)(*args)]

    def energy(h):  # float64 参照
        d = s[:, None] - s[None]
        r = np.linalg.norm((d - np.round(d)) @ h, axis=-1)[np.triu_indices(N_Q, 1)]
        r = r[in_cut]
        return 0.5 * K * ((r - R0) ** 2).sum()
    d0 = s[:, None] - s[None]
    in_cut = np.linalg.norm((d0 - np.round(d0)) @ box, axis=-1)[np.triu_indices(N_Q, 1)] < m.rcut_nm   # 谐和势在截断处不为 0:边集固定
    fd, eps = np.zeros(9), 1e-4
    for q in range(9):
        u = np.zeros(9)
        u[q] = eps
        u = u.reshape(3, 3)
        fd[q] = (8 * (energy(box + u) - energy(box - u)) - energy(box + 2 * u) + energy(box - 2 * u)) / (12 * eps)
    vir = {}
    for form in ("edges", "shared_edges", "shared_vec"):
        plain, full = run(form, box, ()), run(form, box, Q)
        assert all(np.array_equal(a, b) for a, b in zip(plain, full))
        virial, ea = full[-2:]
        # 坐标是 float32:|d| 的相对舍入约 1e-7
        assert np.abs(virial - fd).max() <= 2e-5 * np.abs(fd).max(), form
        assert ea.shape == (N_Q,) and ea.sum() == pytest.approx(full[1][0], rel=1e-14)
        sym = box.T @ virial.reshape(3, 3)   # 应力对称(转动不变)
        assert np.abs(sym - sym.T).max() <= 1e-6 * np.abs(sym).max()
        vir[form] = virial
        only = run(form, box, ("atom_energies",))
        assert np.array_equal(only[-1], ea)
    assert np.abs(vir["edges"] - vir["shared_vec"]).max() <= 1e-12 * np.abs(vir["edges"]).max()


def test_quantities_positions_form():
    m, box = BoxSpring(), np.array([[2.0, 0, 0], [0.1, 2.1, 0], [0.2, 0.3, 2.2]])
    pos = np.random.default_rng(1).random((4, 3))
    fn, spec = export.make_fn_positions(m, 4, 1, Q)
    f, e, _flag, w, ea = jax.jit(fn)(pos.astype(np.float32), box, np.array([3.0]), np.zeros((4, 3), np.float32), np.zeros(1),
                                     np.zeros(1, np.int32), np.zeros(9), np.zeros(4))
    p = pos.astype(np.float32).astype(float)
    d = p[0] - p[1]
    want = 2 * 3.0 * np.outer(d @ np.linalg.inv(box), d) + np.eye(3)
    assert np.allclose(np.asarray(w).reshape(3, 3), want, rtol=1e-12, atol=1e-12)
    assert np.allclose(ea, [0.25 * e[0], 0.75 * e[0], 0, 0]) and len(spec) == 8


class ScaledPairs(Harmonic):
    """两个全局参数:g0 非线性,g1 只乘能量。"""
    globals, globals_default = ["g0", "g1"], [0.3, 1.0]

    def edge_energy(self, src, dst, vec, mask, g):
        r = jnp.sqrt(jnp.sum(vec * vec, axis=1))
        return g[1] * jnp.sum(jnp.where(mask, 0.5 * jnp.exp(-g[0] * r) * (self.rcut_nm - r) ** 2, 0.0))


@pytest.mark.parametrize("quantities", [("parameter_derivatives",), ("virial", "parameter_derivatives")])
def test_parameter_derivatives(quantities):
    """∂E/∂g 与能量对 g 的差分一致;能量、力与不带附加量时逐位相同;三种按边形式都有。"""
    m, n, cap, g, h = ScaledPairs(), N_Q, 45, np.array([0.7, 1.3]), np.diag([1.6, 1.7, 1.8])
    p32 = (np.random.default_rng(4).random((n, 3)) @ h).astype(np.float32)
    pairs = export.brute_pairs(p32.astype(float), h, m.rcut_nm)
    k, buf = len(pairs), np.zeros((cap, 2), np.int32)
    buf[:k] = pairs
    f = (p32[buf[:, 1]] - p32[buf[:, 0]]).astype(float) @ np.linalg.inv(h)
    d = (f - np.round(f)) @ h
    tail = [np.zeros((n, 3), np.float32), np.zeros(1), np.zeros(1, np.int32)]
    made = {"edges": (dict(cap=cap, cap2=cap), lambda v: [p32, buf, np.array([0, k, cap], np.int32), h]),
            "shared_edges": (dict(cap=None, cap2=cap, shared=True), lambda v: [p32, buf, np.array([k, 0], np.int32), h]),
            "shared_vec": (dict(cap=None, cap2=cap, vec_in=True), lambda v: [buf, np.array([k, 0], np.int32), d] + ([h] if v else []))}
    for form, (kw, head) in made.items():
        def run(q, gg):
            fn, spec = export.make_fn(m, n, periodic=True, n_glob=2, quantities=q, **kw)
            args = head("virial" in q) + [gg] + tail + ([np.zeros((cap, 3))] if form == "shared_vec" else []) + [np.zeros(export.quantity_shape(x, n, 2)) for x in q]
            assert [tuple(x.shape) for x in spec] == [np.shape(x) for x in args]
            return [np.asarray(x) for x in jax.jit(fn)(*args)]
        plain, full, eps = run((), g), run(quantities, g), 1e-5
        assert all(np.array_equal(a, b) for a, b in zip(plain, full)), form
        fd = [(run((), g + eps * u)[1][0] - run((), g - eps * u)[1][0]) / (2 * eps) for u in np.eye(2)]
        assert full[-1].shape == (2,) and np.allclose(full[-1], fd, rtol=1e-7, atol=0), form
        assert export.signature(form, 2, quantities).endswith(f"parameter_derivatives f64[G]->{len(full) - 1}")


def test_parameter_derivatives_positions_form():
    m, box = BoxSpring(), np.diag([2.0, 2.1, 2.2])
    pos = np.random.default_rng(1).random((4, 3)).astype(np.float32)
    call = lambda q, k: [np.asarray(x) for x in jax.jit(export.make_fn_positions(m, 4, 1, q)[0])(  # noqa: E731
        pos, box, np.array([k]), np.zeros((4, 3), np.float32), np.zeros(1), np.zeros(1, np.int32), *[np.zeros(export.quantity_shape(x, 4, 1)) for x in q])]
    full = call(("virial", "parameter_derivatives"), 3.0)
    assert full[-1].shape == (1,) and full[-1][0] == pytest.approx((call((), 3.5)[1][0] - call((), 2.5)[1][0]) / 1.0, rel=1e-12)


def test_quantities_signature_and_refusals(tmp_path):
    base = export.signature("shared_vec", 1)
    assert export.signature("shared_vec", 1, Q) == base.replace("vec f64[E,3], ", "vec f64[E,3], box f64[3,3], ", 1) + ", virial f64[9]->4, atom_energies f64[N]->5"
    assert export.signature("edges", 0, ("atom_energies",)) == export.signature("edges", 0) + ", atom_energies f64[N]->3"
    argv = ["--model", f"{__name__}:_load_harmonic", "--symbols", "O,H", "--capacity", "4", "--out", str(tmp_path)]
    for extra, needle in ((["--quantities", "virial"], "periodic"), (["--quantities", "atom_energies"], "edge_energy_atoms"),
                          (["--quantities", "parameter_derivatives"], "no globals"), (["--quantities", "stress", "--periodic"], "known are")):
        with pytest.raises(SystemExit, match=needle):
            export.main(argv + extra)


def test_export_with_two_globals(tmp_path):
    """几个全局参数是一个输入:donate 的位置不随个数变(2026-12-23 之前两个以上时导不出来)。"""
    base = ["--model", f"{__name__}:_load_scaled", "--symbols", "O,H,O", "--periodic", "--pair-capacity", "4", "--quantities", "virial,parameter_derivatives"]
    for k, extra in enumerate((["--capacity", "4"], ["--shared-edges"], ["--shared-vec"])):
        export.main(base + extra + ["--out", str(tmp_path / str(k))])
        assert json.load(open(tmp_path / str(k) / "meta.json"))["quantities"] == ["virial", "parameter_derivatives"]


def _load_scaled(config, symbols):
    return ScaledPairs()


def _load_harmonic(config, symbols):
    return Harmonic()
