"""molink.jaxmlp.batch:按批算的结果与逐个构型调导出函数一致(docs/DESIGN_2026-12-23_BATCH.md)。CPU。"""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from molink.jaxmlp import export  # noqa: E402
from molink.jaxmlp.batch import BatchModel  # noqa: E402

N, BOX = 12, np.array([[1.6, 0, 0], [0.3, 1.7, 0], [-0.2, 0.4, 1.8]])


class Pairs:
    rcut_nm, name, globals, globals_default = 0.6, "pairs", ["g0", "g1"], [0.3, 1.0]

    def type_index(self, symbols):
        return [0] * len(symbols)

    def _e(self, vec, mask, g):
        r = jnp.sqrt(jnp.sum(vec * vec, axis=1))
        return g[1] * jnp.where(mask, 0.5 * jnp.exp(-g[0] * r) * (self.rcut_nm - r) ** 2, 0.0)

    def edge_energy(self, src, dst, vec, mask, g):
        return jnp.sum(self._e(vec, mask, g))

    def edge_energy_atoms(self, src, dst, vec, mask, g):
        e = self._e(vec, mask, g)
        return jnp.sum(e), jnp.zeros(N, e.dtype).at[dst].add(e)


class Whole:
    name = "whole"

    def type_index(self, symbols):
        return [0] * len(symbols)

    def energy(self, pos, box, g):
        return jnp.sum((pos[1:] - pos[:-1]) ** 2)


load_pairs, load_whole = (lambda c, s: Pairs()), (lambda c, s: Whole())


def _dir(path, form="edges", cap=60, periodic=True, **kw):
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({
        "format": "molink.jaxmlp/1", "form": form, "model_adapter": f"{__name__}:load_{'pairs' if form != 'positions' else 'whole'}", "model_config": {},
        "n_atoms": N, "periodic": periodic, "symbols": ",".join(["O"] * N), "rcut_nm": 0.6, "capacity": 70, "pair_capacity": cap,
        "globals": Pairs.globals if form != "positions" else [], "globals_default": Pairs.globals_default if form != "positions" else [], **kw}))
    return str(path)


def _frames(t, seed=0):
    h = np.array([BOX * (1 + 0.01 * k) for k in range(t)])
    return (np.random.default_rng(seed).random((t, N, 3)) @ BOX), h


def _one(x, h, g, atoms=None):
    """参照:导出函数的按边形式,暴力对表"""
    p32, member = x.astype(np.float32), None
    pairs = export.brute_pairs(p32.astype(float), h, 0.6)
    if atoms is not None:
        pairs = pairs[np.isin(pairs, atoms).all(axis=1)]
    buf = np.zeros((70, 2), np.int32); buf[:len(pairs)] = pairs
    q = export.QUANTITIES
    fn, _ = export.make_fn(Pairs(), N, 70, True, 70, 2, quantities=q, member=member)
    r = jax.jit(fn)(p32, buf, np.array([0, len(pairs), 70], np.int32), h, np.asarray(g, float), np.zeros((N, 3), np.float32), np.zeros(1), np.zeros(1, np.int32),
                    *[np.zeros(export.quantity_shape(k, N, 2)) for k in q])
    return {"energy": np.asarray(r[1])[0], "forces": np.asarray(r[0]), **{k: np.asarray(v) for k, v in zip(q, r[3:])}}


WANT = ("energy", "forces", "virial", "atom_energies", "parameter_derivatives")


@pytest.mark.parametrize("batch", [1, 3, 8])
def test_frames_and_states(tmp_path, batch):
    """5 帧 × 2 组参数,批的大小除不尽:每一项都与单独算的一致。"""
    b, (x, h), states = BatchModel(_dir(tmp_path / "m"), batch), _frames(5), [[0.3, 1.0], [0.9, -2.0]]
    r = b.evaluate(x, h, states=states, want=WANT)
    assert {k: v.shape for k, v in r.items()} == {"energy": (5, 2), "forces": (5, 2, N, 3), "virial": (5, 2, 9), "atom_energies": (5, 2, N),
                                                  "parameter_derivatives": (5, 2, 2)}
    for t in range(5):
        for s, g in enumerate(states):
            ref = _one(x[t], h[t], g)
            for k in WANT:
                assert np.allclose(r[k][t, s], ref[k], rtol=1e-6 if k == "forces" else 1e-12, atol=1e-6 if k == "forces" else 1e-12), (k, t, s)
    only = b.evaluate(x, h)
    assert set(only) == {"energy"} and np.allclose(only["energy"], r["energy"][:, 0], rtol=1e-12)


def test_positions_and_boxes_with_units(tmp_path):
    import openmm.unit as u
    b, (x, h) = BatchModel(_dir(tmp_path / "m"), 2), _frames(3)
    ref = b.evaluate(x, h)["energy"]
    for q, v in ((10 * x * u.angstrom, 10 * h * u.angstrom), ([10 * f * u.angstrom for f in x], [10 * f * u.angstrom for f in h])):
        assert np.allclose(b.evaluate(q, v)["energy"], ref, rtol=1e-5)


def test_capacity_grows(tmp_path):
    """截断内的对比容量多:放大容量,不丢边。"""
    (x, h) = _frames(3)
    b, ref = BatchModel(_dir(tmp_path / "m", cap=4), 2), BatchModel(_dir(tmp_path / "r"), 2)
    assert np.allclose(b.evaluate(x, h)["energy"], ref.evaluate(x, h)["energy"], rtol=1e-12) and b.capacity > 4


def _big(tmp_path, n, h, periodic=True, **kw):
    """n 个原子、3 帧(盒子略有不同);同一个导出目录建几个 BatchModel。"""
    d = _dir(tmp_path / "big", cap=12000, n_atoms=n, symbols=",".join(["O"] * n), periodic=periodic)
    H = np.array([h * (1 + 0.01 * k) for k in range(3)])
    x = np.random.default_rng(4).random((3, n, 3)) @ H
    return x, H, [BatchModel(d, 2, neighbors=m, **kw) for m in ("all", "cells")]


@pytest.mark.parametrize("kind", ["triclinic", "thin", "unwrapped", "open"])
def test_cells_give_the_same_edges(tmp_path, kind):
    """元胞表与全部原子对的边表逐位相同:斜盒子、只有 1 / 2 个元胞的方向、没折回盒子的坐标、非周期。"""
    h = np.diag([1.0, 1.5, 9.0]) if kind == "thin" else 2.5 * BOX
    x, H, (a, c) = _big(tmp_path, 400, h, kind != "open")
    if kind == "unwrapped":
        x = x + np.random.default_rng(5).integers(-3, 4, x.shape) @ H
    x32 = x.astype(np.float32)
    (ea, na), (ec, nc) = a._edges(x32, H), c._edges(x32, H)
    assert (a.near.mode, c.near.mode) == ("all", "cells") and np.asarray(na)[:, 0].min() > 100
    assert np.array_equal(ea, ec) and np.array_equal(na, nc)
    ra, rc = (m.evaluate(x, H if kind != "open" else None, want=("energy", "forces")) for m in (a, c))
    assert np.allclose(ra["energy"], rc["energy"], rtol=1e-12) and np.allclose(ra["forces"], rc["forces"], atol=1e-6)


def test_cell_capacity_grows(tmp_path):
    """元胞的槽数和边数的容量都不够:都放大,不丢边。"""
    x, H, (a, c) = _big(tmp_path, 400, 2.5 * BOX, pair_capacity=5)
    c.near.cell_capacity = 1
    assert np.allclose(a.evaluate(x, H)["energy"], c.evaluate(x, H)["energy"], rtol=1e-12)
    assert c.near.cell_capacity > 1 and c.capacity == a.capacity > 5


def test_neighbors_chosen_by_size(tmp_path):
    x, H, _ = _big(tmp_path, 2000, 2.5 * BOX)
    b = BatchModel(str(tmp_path / "big"), 1)
    b.evaluate(x[:1], H[:1])
    assert b.near.mode == "cells" and b.near._all is None   # 没建全部原子对的表
    small, (x, h) = BatchModel(_dir(tmp_path / "m"), 1), _frames(1)
    small.evaluate(x, h)
    assert small.near.mode == "all"
    with pytest.raises(ValueError, match="neighbors must be"):
        BatchModel(str(tmp_path / "m"), 1, neighbors="grid")


def test_region_and_positions_form(tmp_path):
    x, h = _frames(3)
    atoms = [0, 2, 3, 7, 8]
    b = BatchModel(_dir(tmp_path / "region", region={"atoms": atoms}, symbols="O,O,O,O,O"), 2)
    assert b.near.total == 10
    r = b.evaluate(x, h, want=("energy", "forces"))
    c = BatchModel(str(tmp_path / "region"), 2, neighbors="cells").evaluate(x, h, want=("energy", "forces"))
    assert np.allclose(c["energy"], r["energy"], rtol=1e-12) and np.allclose(c["forces"], r["forces"], atol=1e-6)
    for t in range(3):
        ref = _one(x[t], h[t], Pairs.globals_default, atoms)
        assert r["energy"][t] == pytest.approx(ref["energy"], rel=1e-12) and np.allclose(r["forces"][t], ref["forces"], atol=1e-6)
    w = BatchModel(_dir(tmp_path / "w", form="positions", periodic=False), 2).evaluate(x)["energy"]
    assert np.allclose(w, ((x.astype(np.float32)[:, 1:].astype(float) - x.astype(np.float32)[:, :-1]) ** 2).sum((1, 2)), rtol=1e-12)


def test_bad_input(tmp_path):
    d, (x, h) = _dir(tmp_path / "m"), _frames(1)
    b = BatchModel(d, 2)
    for args, msg in ((dict(positions=x[0], boxes=h), "T x 12 x 3"), (dict(positions=x), "needs boxes"), (dict(positions=x, boxes=h, states=[[1.0]]), "S x 2"),
                      (dict(positions=x, boxes=h, want=("stress",)), "want must list")):
        with pytest.raises(ValueError, match=msg):
            b.evaluate(**args)
    with pytest.raises(ValueError, match="batch must be"):
        BatchModel(d, 0)


class Typed(Pairs):
    """能量依赖元素的模型:每原子能量按元素加权,组成错位时看得出来。"""
    globals, globals_default = [], []

    def __init__(self, symbols):
        self.w = jnp.asarray([{"O": 1.0, "H": 0.3, "C": 2.0}[s] for s in symbols])

    def edge_energy_atoms(self, src, dst, vec, mask, g):
        r = jnp.sqrt(jnp.sum(vec * vec, axis=1))
        e = jnp.where(mask, self.w[src] * self.w[dst] * (self.rcut_nm - r) ** 2, 0.0)
        return jnp.sum(e), jnp.zeros(self.w.shape[0], e.dtype).at[dst].add(e)


load_typed = lambda c, s: Typed(s)  # noqa: E731


def _typed_energy(x, sym, h):
    w, e = [{"O": 1.0, "H": 0.3, "C": 2.0}[s] for s in sym], 0.0
    for i in range(len(x)):
        for j in range(i):
            d = x[i] - x[j]
            if h is not None:
                f = d @ np.linalg.inv(h); d = (f - np.round(f)) @ h
            r = np.linalg.norm(d)
            e += 2 * w[i] * w[j] * (0.6 - r) ** 2 if r < 0.6 else 0.0
    return e


@pytest.mark.parametrize("periodic,cap", [(True, None), (False, 3)])
def test_mixed_systems(tmp_path, periodic, cap):
    """原子数、元素、盒子都不同的体系一起算:能量与逐个直接求和一致,力是各自能量的负梯度;容量不够时自动放大。"""
    from molink.jaxmlp.batch import MixedBatch
    d = _dir(tmp_path / "m", globals=[], globals_default=[]); meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    (tmp_path / "m" / "meta.json").write_text(json.dumps({**meta, "model_adapter": f"{__name__}:load_typed"}))
    sym, rng = [["O", "H", "H"], ["C"] * 7, ["H"], ["O", "C", "H", "H", "O"]], np.random.default_rng(2)
    H = [BOX * k for k in (0.8, 1.0, 1.1, 0.9)]
    X = [(rng.random((5, len(s), 3)) @ h).astype(np.float32).astype(float) * (1 if periodic else 0.5) for s, h in zip(sym, H)]
    b = MixedBatch(d, sym, 2, cap)
    r = b.evaluate(X, H if periodic else None, want=("energy", "forces"))
    ref = lambda t, k, x: _typed_energy(x, sym[k], H[k] if periodic else None)  # noqa: E731
    want = np.array([[ref(t, k, X[k][t]) for k in range(4)] for t in range(5)])   # 坐标是 float32,相减有 1e-7 nm 的舍入
    assert r["energy"].shape == (5, 4) and np.allclose(r["energy"], want, rtol=1e-6, atol=1e-6) and (want[:, 2] == 0).all() and [f.shape for f in r["forces"]] == [(5, len(s), 3) for s in sym]
    if cap:
        assert b.capacity > cap
    c = MixedBatch(d, sym, 2, cap, neighbors="cells").evaluate(X, H if periodic else None, want=("energy", "forces"))
    assert np.allclose(c["energy"], r["energy"], rtol=1e-12) and all(np.allclose(p, q, atol=1e-6) for p, q in zip(c["forces"], r["forces"]))
    for k, i, c in ((0, 1, 0), (1, 6, 2), (3, 2, 1)):
        up, dn = X[k][3].copy(), X[k][3].copy()
        up[i, c] += 1e-6; dn[i, c] -= 1e-6
        assert r["forces"][k][3, i, c] == pytest.approx(-(ref(3, k, up) - ref(3, k, dn)) / 2e-6, rel=1e-5, abs=1e-5)
    with pytest.raises(ValueError, match="one T x N x 3 array per system"):
        b.evaluate(X[:2])


class TypedInput(Typed):
    """元素可以换成输入;traces:被编译(追踪)的次数。"""
    traces = 0

    def __init__(self, symbols):
        super().__init__(symbols)
        self.n = len(symbols)

    def type_index(self, symbols):
        if set(symbols) - set("OHC"):
            raise ValueError("unknown element")
        return ["OHC".index(s) for s in symbols]

    def with_types(self, t):
        m = TypedInput.__new__(TypedInput)
        m.n, m.w = self.n, jnp.asarray([1.0, 0.3, 2.0])[t]
        return m

    def edge_energy_atoms(self, *a):
        TypedInput.traces += 1
        return super().edge_energy_atoms(*a)


load_typed_input = lambda c, s: TypedInput(s)  # noqa: E731


@pytest.mark.parametrize("neighbors", ["all", "cells"])
@pytest.mark.parametrize("periodic", [True, False])
def test_changing_the_systems_does_not_recompile(tmp_path, periodic, neighbors):
    """留了位的体系组:换组成、体系数、帧里的盒子都不重编,结果与直接求和一致;放不下时才放大重编。"""
    from molink.jaxmlp.batch import MixedBatch
    d = _dir(tmp_path / "m", globals=[], globals_default=[]); meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    (tmp_path / "m" / "meta.json").write_text(json.dumps({**meta, "model_adapter": f"{__name__}:load_typed_input"}))
    rng = np.random.default_rng(3)

    def check(m, sym):
        H = [BOX * (0.8 + 0.1 * k) for k in range(len(sym))]
        X = [(rng.random((3, len(s), 3)) @ h).astype(np.float32).astype(float) * (1 if periodic else 0.5) for s, h in zip(sym, H)]
        r = m.evaluate(X, H if periodic else None, want=("energy", "forces"))
        want = [[_typed_energy(X[k][t], sym[k], H[k] if periodic else None) for k in range(len(sym))] for t in range(3)]
        assert r["energy"].shape == (3, len(sym)) and np.allclose(r["energy"], want, rtol=1e-6, atol=1e-6)
        assert [f.shape for f in r["forces"]] == [(3, len(s), 3) for s in sym] and all(np.abs(f.sum(1)).max() < 1e-4 for f in r["forces"])
    sets = [[["O"] * 12, ["C", "H", "H", "O"] * 2], [["H"], ["O", "H", "H"], ["C"] * 7], [["H", "O"] * 6]]
    m = MixedBatch(d, sets[0], 2, pair_capacity=200, neighbors=neighbors, reserve={"atoms": 24, "systems": 3})
    m.near.cell_capacity = 24 if neighbors == "cells" else 0   # 容量够用:之后的编译只可能来自组成
    check(m, sets[0])
    TypedInput.traces = 0
    for s in sets[1:] + sets[:1]:
        m.set_systems(s)
        check(m, s)
    assert TypedInput.traces == 0
    with pytest.raises(ValueError, match="unknown element"):
        m.set_systems([["Xx"]])
    check(m, sets[0])
    m.set_systems([["O", "H"]] * 5)
    check(m, [["O", "H"]] * 5)
    assert m.reserve == {"atoms": 24, "systems": 7} and TypedInput.traces > 0
    (tmp_path / "m" / "meta.json").write_text(json.dumps({**meta, "model_adapter": f"{__name__}:load_typed"}))
    with pytest.raises(ValueError, match="no with_types"):
        MixedBatch(d, sets[0], 2, reserve={"atoms": 24, "systems": 3})
    s = MixedBatch(d, sets[0], 2)   # 没留位:照样能换,只是要重编
    s.set_systems(sets[1])
    check(s, sets[1])
