"""二阶导数(docs/DESIGN_2026-12-24_SECOND_DERIVATIVES.md)。参照:暴力对表 + jax.hessian,不经导出路径。CPU。"""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
mm = pytest.importorskip("openmm")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from molink.forces.hessian import ContextHessian  # noqa: E402
from molink.jaxmlp import export, region  # noqa: E402
from molink.jaxmlp.hessian import HessianModel, Operator  # noqa: E402
from test_jaxmlp_batch import BOX, N, Pairs, _dir, _frames  # noqa: E402

G = [0.3, 1.0]


def _energy(x, h, g, atoms=None):
    """测试模型在构型 x 附近的能量函数(近邻固定为 x 处的;判定用 float32 坐标)。"""
    pairs = export.brute_pairs(x.astype(np.float32).astype(float), h, 0.6)
    pairs = pairs if atoms is None else pairs[np.isin(pairs, atoms).all(axis=1)]
    assert len(pairs)
    i, j, inv = pairs[:, 0], pairs[:, 1], np.linalg.inv(h)

    def E(y, g):
        d = y[j] - y[i]
        f = d @ inv
        d = (f - jnp.round(f)) @ h
        return Pairs().edge_energy(None, None, jnp.concatenate([d, -d]), jnp.ones(2 * len(pairs), bool), g)
    return E


def _full(x, h, g=G, atoms=None):
    return np.asarray(jax.hessian(_energy(x, h, jnp.array(g), atoms))(jnp.asarray(x), jnp.array(g)))


@pytest.mark.parametrize("batch,V", [(1, 1), (4, 1), (2, 5), (16, 3)])
def test_hvp_is_the_hessian_times_the_vector(tmp_path, batch, V):
    """方向比 batch 少、多、除不尽;两组参数;同时要能量和力。"""
    (x, h), S = _frames(3), [G, [0.9, -2.0]]
    v = np.random.default_rng(1).normal(size=(3, V, N, 3))
    r = HessianModel(_dir(tmp_path / "m", cap=4), batch).hvp(x, h, v, states=S, want=("energy", "forces", "hvp"))   # 容量从 4 自动放大
    assert r["hvp"].shape == (3, 2, V, N, 3) and r["forces"].shape == (3, 2, N, 3) and r["energy"].shape == (3, 2)
    for t in range(3):
        for s, g in enumerate(S):
            H = _full(x[t], h[t], g)
            assert np.allclose(r["hvp"][t, s], np.einsum("iajb,vjb->via", H, v[t]), rtol=0, atol=1e-10 * np.abs(H).max())
            E = _energy(x[t], h[t], g)
            assert np.isclose(r["energy"][t, s], E(x[t], jnp.array(g)), rtol=1e-12)
            assert np.allclose(r["forces"][t, s], -jax.grad(E)(jnp.asarray(x[t]), jnp.array(g)), atol=1e-10)


def test_one_direction_per_frame_and_units(tmp_path):
    import openmm.unit as u
    b, (x, h) = HessianModel(_dir(tmp_path / "m"), 2), _frames(3)
    v = np.random.default_rng(2).normal(size=x.shape)
    a = b.hvp(x, h, v)["hvp"]
    assert a.shape == x.shape and np.allclose(a, b.hvp(x, h, v[:, None])["hvp"][:, 0])
    assert np.allclose(b.hvp(10 * x * u.angstrom, 10 * h * u.angstrom, v)["hvp"], a, rtol=1e-8)


def test_force_parameter_derivatives(tmp_path):
    (x, h) = _frames(2)
    r = HessianModel(_dir(tmp_path / "m"), 4).hvp(x, h, want=("force_parameter_derivatives",))["force_parameter_derivatives"]
    assert r.shape == (2, 2, N, 3)
    for t in range(2):
        ref = jax.jacobian(lambda g: -jax.grad(_energy(x[t], h[t], g))(jnp.asarray(x[t]), g))(jnp.array(G))
        assert np.allclose(r[t], np.moveaxis(np.asarray(ref), -1, 0), atol=1e-10) and np.abs(r[t]).max() > 1e-3


def test_operator(tmp_path):
    """对称、整体平移是零模;选原子、按质量加权;scipy 的迭代解与稠密对角化一致。"""
    from scipy.sparse.linalg import eigsh
    (x, h), m = _frames(1), np.linspace(1, 16, N)
    b = HessianModel(_dir(tmp_path / "m"), 7)
    H = _full(x[0], h[0]).reshape(3 * N, 3 * N)
    A = b.operator(x[0], h[0])
    D = A.dense()
    assert np.allclose(D, H, atol=1e-10 * np.abs(H).max()) and np.allclose(D, D.T, atol=1e-10 * np.abs(H).max())
    assert np.abs(A @ np.tile([1.0, 0, 0], N)).max() < 1e-10 * np.abs(H).max()
    pick = [7, 2, 5]
    k, w = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in pick]), np.repeat(1 / np.sqrt(m[pick]), 3)
    assert np.allclose(b.operator(x[0], h[0], atoms=pick, masses=m).dense(), w[:, None] * H[np.ix_(k, k)] * w, atol=1e-10 * np.abs(H).max())
    L = b.operator(x[0], h[0], masses=m)
    assert np.allclose(eigsh(L.linear_operator(), k=2, which="LA", v0=np.ones(3 * N))[0], np.linalg.eigvalsh(L.dense())[-2:], rtol=1e-8)
    for bad in ([], [0, 0], [N], [0.5]):
        with pytest.raises(ValueError, match="atoms"):
            Operator(None, N, bad)


def test_region(tmp_path):
    """区域外的行列是 0;区域内与只含这些原子的能量函数相同。"""
    atoms = [9, 1, 4, 6, 3, 11, 0]
    (x, h) = _frames(1)
    b = HessianModel(_dir(tmp_path / "m", region={"atoms": atoms}, symbols=",".join(["O"] * 7)), 8)
    D = b.operator(x[0], h[0], atoms=np.arange(N)).dense()
    H = _full(x[0], h[0], atoms=atoms).reshape(3 * N, 3 * N)
    assert np.allclose(D, H, atol=1e-10 * np.abs(H).max()) and np.abs(H).max() > 0
    assert b.operator(x[0], h[0]).atoms.tolist() == sorted(atoms)


def test_link_atoms():
    """链接 H 的位置随两个原子动:二阶导数要含这一部分(位置对坐标不是线性的)。对照:手写坐标的能量函数。"""
    r = region.check({"n_system": 6, "atoms": [1, 2, 3], "symbols": ["C"] * 3, "links": [{"inside": 1, "outside": 0, "distance_nm": 0.109}]})
    rng = np.random.default_rng(3)
    x = np.array([[0, 0, 0], [0.15, 0, 0], [0.22, 0.12, 0], [0.36, 0.13, 0.04], [0.9, 0.9, 0.9], [1.2, 0.3, 0.8]]) + rng.normal(0, 0.005, (6, 3))
    h, g = 2.0 * np.eye(3), jnp.array(G)
    m = region.RegionModel(Pairs(), r)
    fn = export.make_fn(m, 6, None, True, 10, 2, shared=True, energy_only=True)
    e = np.zeros((10, 2), np.int32)
    e[:3] = [[1, 2], [1, 3], [2, 3]]

    def E(y):
        z = jnp.concatenate([y[1:4], (y[1] + 0.109 * (y[0] - y[1]) / jnp.linalg.norm(y[0] - y[1]))[None]])
        i, j = np.triu_indices(4, 1)
        d = z[j] - z[i]
        return Pairs().edge_energy(None, None, jnp.concatenate([d, -d]), jnp.ones(12, bool), g)
    H = np.asarray(jax.hessian(E)(jnp.asarray(x))).reshape(18, 18)
    got = np.asarray(jax.hessian(lambda y: fn(y, e, np.array([3, 0]), h, g))(jnp.asarray(x))).reshape(18, 18)
    assert np.allclose(got, H, atol=1e-10 * np.abs(H).max()) and np.abs(H[:3]).max() > 1e-3   # 外面的原子 0 有贡献


def test_positions_form(tmp_path):
    b = HessianModel(_dir(tmp_path / "m", "positions", periodic=False), 5)
    x = np.random.default_rng(0).random((N, 3))
    D = b.operator(x).dense()
    one = 2 * (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)); one[0, 0] = one[-1, -1] = 2   # E = Σ (x[i+1] − x[i])²
    assert np.allclose(D, np.kron(one, np.eye(3)), atol=1e-12)


def test_bad_input(tmp_path):
    b, (x, h) = HessianModel(_dir(tmp_path / "m"), 2), _frames(2)
    v = np.zeros((2, N, 3))
    for a, kw, said in (((x, None, v), {}, "needs boxes"), ((x, h), {}, "give vectors"), ((x, h, v), {"want": ("energy",)}, "give vectors"), ((x, h, v[:1]), {}, "vectors must"),
                        ((x[:, :3], h, v), {}, "positions must"), ((x, h, v), {"want": ("hess",)}, "want must"), ((x, h, v), {"states": [[1.0]]}, "states must")):
        with pytest.raises(ValueError, match=said):
            b.hvp(*a, **kw)


# ---- 整个 Context ----

class _Force:
    """MOLINKForce 的替身:两个 jax_mlp 模块,权重 0.5·mu 与 −2;模块的全局参数 g0、g1 = Context 的 lam、mu。"""
    getName, getForceGroup, getNumModules = lambda s: "MOLINKForce", lambda s: 5, lambda s: 2
    getModuleObserveOnly, getModuleProducesForces = lambda s, m: False, lambda s, m: True
    setModuleWeight = None
    getModuleWeight, getModuleWeightParameter = lambda s, m: [0.5, -2.0][m], lambda s, m: ["mu", ""][m]
    getNumGlobalParameters, getGlobalParameterName = lambda s, m: 2, lambda s, k, m: ["lam", "mu"][k]
    getModuleStateFormat = lambda s, c, m: ""  # noqa: E731

    def __init__(self, dirs):
        self.dirs, self.generation = dirs, 1

    def getModuleInfo(self, c, m):
        return json.dumps({"library": "/l.so", "generation": self.generation, "config": json.dumps({"executable": "x", "meta": f"{self.dirs[m]}/meta.json"})})


@pytest.fixture
def context(tmp_path, monkeypatch):
    from molink.forces import states
    (x, h), s = _frames(1), mm.System()
    s.setDefaultPeriodicBoxVectors(*h[0])
    bond, spring = mm.HarmonicBondForce(), mm.CustomBondForce("lam^2*50*r^4")
    spring.addGlobalParameter("lam", 0.3)
    hold = mm.CustomExternalForce("0*(lam+mu)"); hold.addGlobalParameter("lam", 0.3); hold.addGlobalParameter("mu", 1.4)   # 替身所在的力组
    for i in range(N):
        s.addParticle(12.0); hold.addParticle(i)
    for i in range(N - 1):
        bond.addBond(i, i + 1, 0.2, 300.0)
    spring.addBond(0, 5)
    for g, f in ((0, bond), (1, spring), (5, hold)):
        f.setForceGroup(g); s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(x[0]); c.setVelocities(np.ones((N, 3)))
    fake = _Force([_dir(tmp_path / "a"), _dir(tmp_path / "b", cap=50)])
    monkeypatch.setattr(states, "_forces", lambda _s: [fake])
    return c, x[0], h[0], fake


def _mm_hessian(x):
    def E(y):
        r = jnp.linalg.norm(y[1:] - y[:-1], axis=1)
        return jnp.sum(150.0 * (r - 0.2) ** 2) + 0.09 * 50 * jnp.sum((y[0] - y[5]) ** 2) ** 2
    return np.asarray(jax.hessian(E)(jnp.asarray(x)))


def test_context_adds_modules_by_weight_and_differentiates_the_rest(context):
    c, x, h, _f = context
    H = ContextHessian(c, 4, step_nm=1e-4)
    ml = (0.5 * 1.4 - 2.0) * _full(x, h, [0.3, 1.4])
    ref = ml + _mm_hessian(x)
    v = np.random.default_rng(5).normal(size=(3, N, 3)); v[2] = 0
    got = H.hvp(v)
    scale = np.abs(ref).max()
    assert np.allclose(got, np.einsum("iajb,vjb->via", ref, v), atol=1e-5 * scale) and not got[2].any()
    assert np.allclose(H.hvp(1e3 * v[0]), 1e3 * got[0], rtol=1e-9)      # 步长按位移最大的原子算,与方向的长度无关
    assert np.allclose(H.operator().dense(), ref.reshape(3 * N, 3 * N), atol=1e-5 * scale)
    st = c.getState(getPositions=True, getVelocities=True)
    assert np.array_equal(st.getPositions(asNumpy=True)._value, x) and (st.getVelocities(asNumpy=True)._value == 1).all()
    assert "2 jax_mlp module(s), differentiated by JAX" in H.plan_text() and "groups [0, 1]" in H.plan_text()
    c.setParameter("mu", 4.0)     # 权重与参数跟着 Context;权重正好抵消为 0
    assert np.allclose(H.hvp(v[0]), np.einsum("iajb,jb->ia", _mm_hessian(x), v[0]), atol=1e-5 * scale)


def test_context_force_parameter_derivative(context):
    """lam:模块的参数,也在一个 CustomBondForce 里;mu:模块的参数,也是权重。"""
    c, x, h, _f = context
    H = ContextHessian(c, 4)

    def force(lam, mu):
        r = x[0] - x[5]
        f = -(0.5 * mu - 2.0) * np.asarray(jax.grad(_energy(x, h, None))(jnp.asarray(x), jnp.array([lam, mu])))
        k = -lam ** 2 * 200 * (r @ r) * r
        f[0] += k; f[5] -= k
        return f
    for n, d in (("lam", (1e-4, 0)), ("mu", (0, 1e-4))):
        ref = (force(0.3 + d[0], 1.4 + d[1]) - force(0.3 - d[0], 1.4 - d[1])) / 2e-4
        got = H.force_parameter_derivative(n, step=1e-3 if n == "lam" else None)
        assert np.allclose(got, ref, atol=1e-6 * np.abs(ref).max()), n
    with pytest.raises(ValueError, match="difference step"):
        H.force_parameter_derivative("lam")
    with pytest.raises(ValueError, match="give step_nm"):
        H.hvp(np.zeros((N, 3)))
    assert c.getParameter("lam") == 0.3


def test_context_follows_replacements_and_refuses_virtual_sites(context):
    c, x, h, f = context
    H, v = ContextHessian(c, 4, step_nm=1e-4), np.random.default_rng(6).normal(size=(N, 3))
    H.hvp(v)
    made = H._models[5][0]
    H.hvp(v)
    assert H._models[5][0] is made
    f.generation = 2
    H.hvp(v)
    assert H._models[5][0] is not made
    s = mm.System(); [s.addParticle(q) for q in (1.0, 1.0, 0.0)]; s.setVirtualSite(2, mm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
    with pytest.raises(ValueError, match="virtual sites"):
        ContextHessian(mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")), 1)
