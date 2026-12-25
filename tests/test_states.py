"""多个 Hamiltonian 的能量与参数导数(docs/DESIGN_2026-12-23_STATES.md):与逐个状态设参数、整体评估对照。
带 MOLINKForce 的在 experiments/2026-12-23_states。"""
import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from molink import compose
from molink.forces.states import States, Writer
from molink.runtime.events import ORDER_OBSERVE, EventSchedule

N = 24
KJ = u.kilojoule_per_mole


def _system(cv_registered=True):
    """bond:无参数;custom:λ 登记了导数;cv:嵌着的力用 λ;nb:PME,电荷随 λ_q 偏移,倒空间单独一组;未用的 other。"""
    s = mm.System()
    s.setDefaultPeriodicBoxVectors([2, 0, 0], [0, 2, 0], [0, 0, 2])
    nb, bond, cust = mm.NonbondedForce(), mm.HarmonicBondForce(), mm.CustomBondForce("lam^2*k*(r-0.3)^2+other*r")
    nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(0.9); nb.setReciprocalSpaceForceGroup(4); nb.addGlobalParameter("lam_q", 1.0)
    for n, v in (("lam", 0.5), ("k", 30.0), ("other", 1.0)):
        cust.addGlobalParameter(n, v)
    cust.addEnergyParameterDerivative("lam")
    for i in range(N):
        s.addParticle(12.0)
        nb.addParticle(0.0, 0.2, 0.1)
        nb.addParticleParameterOffset("lam_q", i, 0.3 * (-1) ** i, 0, 0)
    for i in range(0, N, 2):
        bond.addBond(i, i + 1, 0.2, 100.0); cust.addBond(i, i + 1)
    inner = mm.CustomBondForce("lam*r"); inner.addGlobalParameter("lam", 0.5); inner.addBond(0, 5)
    if cv_registered:
        inner.addEnergyParameterDerivative("lam")
    cv = mm.CustomCVForce("lam*q^2"); cv.addGlobalParameter("lam", 0.5); cv.addCollectiveVariable("q", inner); cv.addEnergyParameterDerivative("lam")
    for g, f in enumerate((nb, bond, cust, cv)):
        f.setForceGroup(g); s.addForce(f)
    s.addForce(mm.MonteCarloBarostat(1.0, 300.0))
    return s


def _context(**kw):
    c = mm.Context(_system(**kw), mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(_x(0))
    return c


def _x(seed):
    g = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], float)[:N] * 0.6 + 0.2
    return g + np.random.default_rng(seed).uniform(-0.05, 0.05, (N, 3))


def _brute(c, state):
    old = dict(c.getParameters())
    for n, v in state.items():
        c.setParameter(n, v)
    e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    for n, v in old.items():
        c.setParameter(n, v)
    return e


STATES = [{"lam": a, "lam_q": q} for a in (0.0, 0.5, 1.0) for q in (0.2, 1.0)] + [{"lam": 0.5}]


def test_energies_match_setting_each_state():
    c = _context()
    before = dict(c.getParameters())
    s = States(c, STATES)
    U = s.evaluate()["energies"]
    ref = np.array([_brute(c, x) for x in STATES])
    assert np.allclose(U, ref, rtol=1e-12, atol=0) and np.ptp(ref) > 1 and dict(c.getParameters()) == before
    # 公共项只算一次:bond 等 1 次,PME(实空间 + 倒空间一起)2 次,λ 的两个力一起 3 次
    assert s.evaluations == 6 == sum(r["evaluations"] for r in s.plan())
    assert [r["evaluations"] for r in s.plan() if 4 in r["force_groups"]] == [2] and "6 evaluations per frame" in s.plan_text()


def test_missing_parameters_follow_the_context():
    c = _context()
    s = States(c, [{"lam": 1.0}, {}])
    a = s.evaluate()["energies"]
    c.setParameter("lam_q", 0.3); c.setParameter("lam", 0.2)
    b = s.evaluate()["energies"]
    assert np.allclose(b, [_brute(c, {"lam": 1.0}), _brute(c, {})], rtol=1e-12) and not np.allclose(a, b)


@pytest.mark.parametrize("registered", [True, False])
def test_derivatives(registered):
    c = _context(cv_registered=registered)
    if not registered:   # 内层的力没登记:OpenMM 的导数会不报错地少一项,不能用
        with pytest.raises(ValueError, match="CustomCVForce"):
            States(c, STATES, ["lam"])
    with pytest.raises(ValueError, match="NonbondedForce"):
        States(c, STATES, {"lam": 1e-3, "lam_q": None})
    r = States(c, STATES, {"lam": None if registered else 1e-3, "lam_q": 1e-2}).evaluate()
    for n in ("lam", "lam_q"):
        h, full = 1e-3, [{"lam": 0.5, "lam_q": 1.0, **x} for x in STATES]
        ref = [(_brute(c, {**x, n: x[n] + h}) - _brute(c, {**x, n: x[n] - h})) / (2 * h) for x in full]
        # λ 最高 3 次(λ·(λr)²):差分误差 h²·r² ≈ 1e-6;λ_q 是 2 次,差分没有截断误差
        assert np.allclose(r["derivatives"][n], ref, rtol=1e-6, atol=1e-5)


def test_frames_and_restore():
    c = _context()
    s, X, B = States(c, STATES[:3], ["lam"]), [_x(k) for k in range(1, 4)], [np.eye(3) * b for b in (2.0, 2.1, 2.2)]
    r = s.evaluate_frames(X, B)
    assert r["energies"].shape == r["derivatives"]["lam"].shape == (3, 3)
    st = c.getState(getPositions=True)
    assert np.allclose(st.getPositions(asNumpy=True)._value, _x(0), atol=0) and st.getPeriodicBoxVectors()[0][0]._value == 2.0
    c.setPeriodicBoxVectors(*B[2]); c.setPositions(X[2])
    assert np.allclose(r["energies"][2], [_brute(c, x) for x in STATES[:3]], rtol=1e-12)


def test_trajectory_is_unchanged():
    end = []
    for on in (False, True):
        c = _context()
        s = States(c, STATES, {"lam": None, "lam_q": 1e-2})
        for _ in range(5):
            c.getIntegrator().step(4)
            if on:
                s.evaluate()
        end.append(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
    assert np.array_equal(*end)


@pytest.mark.parametrize("states,der,msg", [([], None, "non-empty list"), ([{"lam": True}], None, "finite number"), ([{"nope": 1.0}], None, "no parameter"),
                                            ([{"lam": 1.0}], {"lam": 0.0}, "difference step"), ([{"lam": 1.0}], "lam", "list of Context")])
def test_bad_input(states, der, msg):
    with pytest.raises(ValueError, match=msg):
        States(_context(), states, der)


def test_writer_and_resume(tmp_path):
    c = _context()
    w = Writer(c, str(tmp_path), STATES[:2], ["lam"])
    w.start(0)
    for k in (10, 20, 30):
        w.write(k)
    w.start(20)
    rows = (tmp_path / "states.csv").read_text().splitlines()
    assert rows[0] == "step,U_0,U_1,dU_dlam_0,dU_dlam_1" and [r.split(",")[0] for r in rows[1:]] == ["10", "20"]
    assert float(rows[1].split(",")[2]) == w.states.evaluate()["energies"][1]


def _table(path):
    head, *rows = [r.split(",") for r in (path / "states.csv").read_text().splitlines()]
    return [dict(zip(head, map(float, r))) for r in rows]


def test_resume_keeps_the_meaning_of_the_columns(tmp_path):
    """run 的身份比对不看 derivatives 的键顺序:换了顺序续跑,列名与数值仍要对得上。"""
    c, d = _context(), {"lam": None, "lam_q": 1e-2}
    w = Writer(c, str(tmp_path), STATES[:2], d)
    w.start(0); w.write(10); w.write(20)
    head = (tmp_path / "states.csv").read_text().splitlines()[0]
    w = Writer(c, str(tmp_path), STATES[:2], dict(reversed(d.items())))
    w.start(10); w.write(20)
    a, b = _table(tmp_path)
    assert (tmp_path / "states.csv").read_text().splitlines()[0] == head
    assert {k: v for k, v in a.items() if k != "step"} == {k: v for k, v in b.items() if k != "step"} and a["dU_dlam_0"] != a["dU_dlam_q_0"]
    before = (tmp_path / "states.csv").read_bytes()
    for states, der in ((STATES[:3], d), (STATES[:2], ["lam"])):
        with pytest.raises(ValueError, match="columns"):
            Writer(c, str(tmp_path), states, der).start(20)
    assert (tmp_path / "states.csv").read_bytes() == before


def test_compose_spec():
    base = {"molink_compose": 1, "components": [{"id": "a", "manifest": "jax_mlp", "instance": {"model_dir": "/m"}}]}
    s = compose.load_spec({**base, "states": {"every": 50, "states": [{"lam": 0}, {"lam": 1}], "derivatives": ["lam"]}})
    assert s["states"] == {"every": 50, "states": [{"lam": 0.0}, {"lam": 1.0}], "derivatives": {"lam": None}} == compose.load_spec(s)["states"]
    with pytest.raises(ValueError, match="needs every and states"):
        compose.load_spec({**base, "states": {"states": [{}]}})
    assert EventSchedule({"states": 5, "save": 10, "observe": 10}, ORDER_OBSERVE).events_at(10) == ["observe", "states", "save"]


class _Molink:
    """MOLINKForce 的替身:模块 0 的能量 lam^2·3(自己的参数,登记了导数),权重 0.5·mu;模块 1 常数 2,权重 lam;模块 2 只观测。"""
    log = []

    def __init__(self, registered=True):
        self.registered = registered

    addEnergyParameterDerivative = None
    getName = lambda self: "MOLINKForce"  # noqa: E731
    getForceGroup = lambda self: 5  # noqa: E731
    getNumModules = lambda self: 3  # noqa: E731
    getModuleObserveOnly = lambda self, m: m == 2  # noqa: E731
    getModuleProducesForces = lambda self, m: True  # noqa: E731
    getModuleWeight = lambda self, m: [0.5, 1.0, 1.0][m]  # noqa: E731
    getModuleWeightParameter = lambda self, m: ["mu", "lam", ""][m]  # noqa: E731
    getModuleConfig = lambda self, m: "{}"  # noqa: E731
    getNumGlobalParameters = lambda self, m: [1, 0, 1][m]  # noqa: E731
    getGlobalParameterName = lambda self, i, m: "lam"  # noqa: E731
    getNumEnergyParameterDerivatives = lambda self: int(self.registered)  # noqa: E731
    getEnergyParameterDerivativeName = lambda self, i: "lam"  # noqa: E731
    needsParameterDerivatives = lambda self, m: self.registered and m == 0  # noqa: E731
    getModuleEnergies = lambda self, c: [3 * c.getParameter("lam") ** 2, 2.0, float("nan")]  # noqa: E731
    getModuleParameterDerivatives = lambda self, c, m: [6 * c.getParameter("lam")]  # noqa: E731


@pytest.mark.parametrize("registered", [True, False])
def test_module_derivatives_with_weights(monkeypatch, registered):
    """U = 0.5·mu·3·lam² + lam·2:模块自己的导数按权重加,再加权重项;没登记时要差分步长。"""
    from molink.forces import states
    s = mm.System(); s.addParticle(1.0)
    f = mm.CustomExternalForce("0*(lam+mu)"); f.addGlobalParameter("lam", 0.5); f.addGlobalParameter("mu", 1.0); f.addParticle(0); f.setForceGroup(5); s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")); c.setPositions([[0, 0, 0]])
    fake = _Molink(registered)
    monkeypatch.setattr(states, "_forces", lambda _s: [fake])
    grid = [{"lam": a, "mu": b} for a in (0.5, 2.0) for b in (0.0, 4.0)]
    if not registered:
        with pytest.raises(ValueError, match="difference step"):
            States(c, grid, ["lam"])
    h = States(c, grid, {"lam": None if registered else 0.25, "mu": None})
    r = h.evaluate()
    lam, mu = np.array([x["lam"] for x in grid]), np.array([x["mu"] for x in grid])
    assert np.allclose(r["energies"], 1.5 * mu * lam ** 2 + 2 * lam) and np.allclose(r["derivatives"]["mu"], 1.5 * lam ** 2)
    assert np.allclose(r["derivatives"]["lam"], 3 * mu * lam + 2) and h.evaluations == (2 if registered else 6)
    assert h.plan()[0]["derivatives"] == {"lam": "force" if registered else "difference", "mu": "weight"}


class _Weighted(_Molink):
    """只有权重带 λ:模块 0 能量 7,权重 lam;模块 1 能量 2,权重 1;没有登记导数。"""
    getNumEnergyParameterDerivatives = lambda self: 0  # noqa: E731
    getModuleWeight = lambda self, m: 1.0  # noqa: E731
    getModuleWeightParameter = lambda self, m: ["lam", "", ""][m]  # noqa: E731
    getNumGlobalParameters = lambda self, m: 0  # noqa: E731
    getModuleEnergies = lambda self, c: [7.0, 2.0, float("nan")]  # noqa: E731


def test_weighted_module_in_the_group_of_another_force(monkeypatch):
    """多时间步加 λ:模型(权重 λ)与 −λ·(区域内 MM)同组。U = 7·lam + 2 − lam²·3,导数不用差分。"""
    from molink.forces import states
    s = mm.System(); s.addParticle(1.0); s.addParticle(1.0)
    for name, e, reg in (("MOLINKForce", "7*lam+2", False), ("subtracted", "-3*lam^2", True)):
        f = mm.CustomBondForce(e); f.setName(name); f.addGlobalParameter("lam", 0.5); f.addBond(0, 1); f.setForceGroup(5); s.addForce(f)
        if reg:
            f.addEnergyParameterDerivative("lam")
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")); c.setPositions([[0, 0, 0], [1, 0, 0]])
    monkeypatch.setattr(states, "_forces", lambda _s: [_Weighted()])
    monkeypatch.setattr(States, "_is_molink", staticmethod(lambda f: f.getName() == "MOLINKForce"))
    lam = np.array([0.0, 0.5, 2.0])
    h = States(c, [{"lam": v} for v in lam], ["lam"]); r = h.evaluate()
    assert np.allclose(r["energies"], 7 * lam + 2 - 3 * lam ** 2) and np.allclose(r["derivatives"]["lam"], 7 - 6 * lam) and h.evaluations == 3
    assert h.plan()[0]["derivatives"] == {"lam": "force"} and c.getParameter("lam") == 0.5


class _Square:
    """BatchModel 的替身:能量 = scale·Σ x²。"""

    def __init__(self, path, batch):
        self.scale = float(path.rsplit("/", 1)[1])

    def evaluate(self, positions, boxes, states, want):
        return {"energy": self.scale * np.einsum("tij,tij->t", positions, positions)[:, None]}


class _Batched(_Molink):
    """一个 jax_mlp 模块;每个 Context 各自的 {generation, 模型};Force 上写的是最后一次换的。"""
    getNumModules = lambda self: 1  # noqa: E731
    getModuleObserveOnly = lambda self, m: False  # noqa: E731
    getModuleWeight = lambda self, m: 1.0  # noqa: E731
    getModuleWeightParameter = lambda self, m: ""  # noqa: E731
    getNumGlobalParameters = lambda self, m: 0  # noqa: E731
    getModuleStateFormat = lambda self, c, m: ""  # noqa: E731

    def __init__(self):
        self.running = {}

    def getModuleInfo(self, c, m):
        g, name = self.running.get(id(c), (1, "1"))
        return __import__("json").dumps({"library": "/l.so", "generation": g, "config": __import__("json").dumps({"executable": "x", "meta": f"/m/{name}/meta.json"})})


@pytest.fixture
def batched(monkeypatch):
    from molink.forces import states
    from molink.jaxmlp import batch
    s = mm.System(); [s.addParticle(1.0) for _ in range(2)]
    f = mm.CustomExternalForce("0*lam"); f.addGlobalParameter("lam", 0.5); f.addParticle(0); f.setForceGroup(5); s.addForce(f)
    ctx = [mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")) for _ in range(2)]
    fake = _Batched()
    monkeypatch.setattr(states, "_forces", lambda _s: [fake])
    monkeypatch.setattr(batch, "BatchModel", _Square)
    return fake, ctx


def test_batched_models_follow_replacements(batched):
    fake, (a, b) = batched
    x, box = np.ones((3, 2, 3)), np.array([np.eye(3)] * 3)
    ha, hb = States(a, [{}], batch=2), States(b, [{}], batch=2)
    e = lambda h: h.evaluate_frames(x, box)["energies"][0, 0]  # noqa: E731
    assert e(ha) == e(hb) == 6.0
    fake.running[id(a)] = (2, "2")   # 只换了 a
    assert e(ha) == 12.0 and e(hb) == 6.0 and States(b, [{}], batch=2).evaluate_frames(x, box)["energies"][0, 0] == 6.0
    made = ha.parts[0].batch
    e(ha)
    assert ha.parts[0].batch is made   # 没换就不重建
    fake.running[id(a)] = (3, "2")   # 同一个目录重新导出后替换:config 相同,实例不同
    e(ha)
    assert ha.parts[0].batch is not made


def test_frames_with_units(batched):
    _fake, (a, _b) = batched
    x, box = np.random.default_rng(0).random((3, 2, 3)), np.array([np.eye(3) * 2.0] * 3)
    c = _context()
    X = np.array([_x(k) for k in range(2)])
    B = np.array([np.eye(3) * 2.1] * 2)
    for h, p, v in ((States(a, [{}], batch=2), x, box), (States(c, STATES[:2]), X, B)):
        ref = h.evaluate_frames(p, v)["energies"]
        for q, w in ((10 * p * u.angstrom, 10 * v * u.angstrom), ([10 * z * u.angstrom for z in p], [[mm.Vec3(*(10 * r)) for r in z] * u.angstrom for z in v])):
            assert np.allclose(h.evaluate_frames(q, w)["energies"], ref, rtol=1e-10)
