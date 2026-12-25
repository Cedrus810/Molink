"""MM → ML/MM 的自由能:区域内 MM 的 (1 − λ) 开关、λ 窗口的配置、TI / MBAR(docs/DESIGN_2026-12-23_FREE_ENERGY.md)。CPU。"""
import json

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
from molink import free_energy as fe  # noqa: E402
from molink.system_patch import SystemPatchError, apply_patches  # noqa: E402

N, REGION = 30, [3, 4, 5, 6, 7, 8]


def _system(method="PME", switch=True):
    """两个 6 原子的链 + 单原子;链里有键、角、两种二面角、1-4 exception;链 0 是 3–8。"""
    s, nb = mm.System(), mm.NonbondedForce()
    bond, angle, tors, rb = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce(), mm.RBTorsionForce()
    tilt = 0 if method == "Ewald" else 1   # Ewald 不支持斜盒子
    s.setDefaultPeriodicBoxVectors([2.4, 0, 0], [0.3 * tilt, 2.3, 0], [-0.2 * tilt, 0.1 * tilt, 2.2])
    nb.setNonbondedMethod(getattr(nb, method)); nb.setCutoffDistance(0.45); nb.setUseSwitchingFunction(switch); nb.setSwitchingDistance(0.3); nb.setEwaldErrorTolerance(1e-6)
    for i in range(N):
        s.addParticle(12.0); nb.addParticle(0.3 * (-1) ** i + 0.01 * (i % 3), 0.2 + 0.01 * (i % 4), 0.4 + 0.1 * (i % 2))
    for a in (3, 9):
        for k in range(a, a + 5):
            bond.addBond(k, k + 1, 0.15, 5000.0); nb.addException(k, k + 1, 0, 1, 0)
        for k in range(a, a + 4):
            angle.addAngle(k, k + 1, k + 2, 1.9, 300.0); nb.addException(k, k + 2, 0, 1, 0)
        for k in range(a, a + 3):
            tors.addTorsion(k, k + 1, k + 2, k + 3, 3, 0.4, 5.0); nb.addException(k, k + 3, 0.05, 0.25, 0.2)
        rb.addTorsion(a, a + 1, a + 2, a + 3, 1.0, -2.0, 0.5, 0.7, -0.3, 0.2)
    [s.addForce(f) for f in (nb, bond, angle, tors, rb)]
    return s


def _positions():
    rng = np.random.default_rng(5)
    x = np.array([[i, j, k] for i in range(4) for j in range(4) for k in range(4)], float)[rng.permutation(64)[:N]] * 0.55 + 0.1
    for a in (3, 9):   # 链:伸直到首尾超过截断
        x[a:a + 6] = x[a] + np.cumsum(np.vstack([[0, 0, 0], np.tile([0.11, 0.06, 0.02], (5, 1)) * [[1], [1], [1], [1], [1]]]), axis=0) + rng.normal(0, 0.02, (6, 3))
    return x


def _state(s, x, lam=None):
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(x)
    if lam is not None:
        c.setParameter("lam", lam)
    st = c.getState(getEnergy=True, getForces=True, getParameterDerivatives=lam is not None)
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value), dict(st.getEnergyParameterDerivatives()) if lam is not None else {}


@pytest.mark.parametrize("method,switch", [("PME", True), ("PME", False), ("Ewald", False), ("NoCutoff", False)])
def test_switch_goes_from_the_full_mm_to_the_region_without_mm(method, switch):
    x = _positions()
    r = np.linalg.norm(x[REGION][:, None] - x[REGION][None], axis=-1)
    assert method == "NoCutoff" or r.max() > 0.45   # 区域里有超过截断的原子对
    full, off, s = _system(method, switch), _system(method, switch), _system(method, switch)
    apply_patches(off, [{"op": "mask_region_bonded", "atoms": REGION}, {"op": "add_nonbonded_exclusions", "atoms": REGION, "on_conflict": "zero"}])
    rec = apply_patches(s, [{"op": "switch_region_mm", "atoms": REGION, "parameter": "lam", "default": 0.25}])["results"][0]
    assert {a["name"].split(":")[1]: a["terms"] for a in rec["added"]} == {"bonds": 5, "angles": 4, "torsions": 3, "rb_torsions": 1, "nonbonded": 6}
    (e0, f0, _), (e1, f1, _) = _state(full, x), _state(off, x)
    scale = np.abs(f0).max()
    assert abs(e0 - e1) > 1
    for lam in (0.0, 0.3, 1.0):
        e, f, d = _state(s, x, lam)
        assert e == pytest.approx((1 - lam) * e0 + lam * e1, abs=1e-6 * max(abs(e0), abs(e1))) and np.abs(f - (1 - lam) * f0 - lam * f1).max() < 1e-6 * scale
        assert d["lam"] == pytest.approx(e1 - e0, rel=1e-6)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    assert c.getParameter("lam") == 0.25
    from molink.forces.states import States
    c.setPositions(x)
    st = States(c, [{"lam": v} for v in (0.0, 0.5, 1.0)], ["lam"])
    r = st.evaluate()
    assert np.allclose(r["energies"], [e0, (e0 + e1) / 2, e1], rtol=1e-6) and np.allclose(r["derivatives"]["lam"], e1 - e0, rtol=1e-6)
    assert st.evaluations == 4 and rec["force_group"] == 31   # 不随 λ 变的(含 PME)只算一次
    from molink.jaxmlp.region import mm_terms_inside
    assert mm_terms_inside(s, REGION)["bonded"] == {} and mm_terms_inside(s, REGION)["nonbonded_pairs"] == 0


def test_switch_refuses_what_it_cannot_scale():
    p = {"op": "switch_region_mm", "atoms": REGION, "parameter": "lam"}
    s = _system("CutoffPeriodic")
    before = mm.XmlSerializer.serialize(s)
    with pytest.raises(SystemPatchError, match="only NoCutoff, Ewald and PME"):
        apply_patches(s, [p])
    assert mm.XmlSerializer.serialize(s) == before
    s = _system(); f = mm.CustomNonbondedForce("r"); [f.addParticle([]) for _ in range(N)]; s.addForce(f)
    with pytest.raises(SystemPatchError, match="CustomNonbondedForce"):
        apply_patches(s, [p])
    s = _system(); f = mm.CMAPTorsionForce(); f.addMap(2, [1.0] * 4); f.addTorsion(0, 3, 4, 5, 6, 4, 5, 6, 7); s.addForce(f)
    with pytest.raises(SystemPatchError, match="CMAP"):
        apply_patches(s, [p])
    for bad, msg in (({"parameter": "a b"}, "must be a name"), ({"default": "x"}, "must be a number"), ({"lam": 1}, "unknown keys")):
        with pytest.raises(SystemPatchError, match=msg):
            apply_patches(_system(), [{**p, **bad}])


def _harmonic(lams, T, frames, seed=0, k0=100.0, k1=400.0, c=-5.0e5):
    """U(λ) = (1 − λ)·½k0 x² + λ·(½k1 (x − 0.05)² + c):每个窗口都是高斯,可以直接抽样;ΔF 有解析值。"""
    kt, rng, U, dU = fe.KB * T, np.random.default_rng(seed), [], []
    lams = np.asarray(lams, float)
    for lam in lams:
        k = (1 - lam) * k0 + lam * k1
        x = rng.normal(lam * k1 * 0.05 / k, np.sqrt(kt / k), frames)
        a, b = 0.5 * k0 * x ** 2, 0.5 * k1 * (x - 0.05) ** 2 + c
        U.append((1 - lams) * a[:, None] + lams * b[:, None]); dU.append(b - a)
    return U, dU, c + 0.5 * kt * np.log(k1 / k0)


def test_ti_and_mbar_against_the_exact_value():
    lams = np.linspace(0, 1, 11)
    U, dU, exact = _harmonic(lams, 300.0, 4000)
    r = fe.estimate(U, dU, lams, 300.0, bootstrap=50)
    assert abs(r["MBAR_kJmol"] - exact) < 4 * r["MBAR_error_kJmol"] < 0.2
    assert abs(r["TI_kJmol"] - exact) < 4 * r["TI_error_kJmol"] + 0.05   # 梯形积分另有离散误差
    assert min(r["neighbor_overlap"]) > 0.05 and r["MBAR_profile_kJmol"][0] == 0 and len(fe.text(r).splitlines()) == 15
    spread = [fe.estimate(*_harmonic(lams, 300.0, 400, seed)[:2], lams, 300.0, bootstrap=2)["MBAR_kJmol"] for seed in range(1, 31)]
    err = fe.estimate(*_harmonic(lams, 300.0, 400, 99)[:2], lams, 300.0, bootstrap=100)["MBAR_error_kJmol"]
    assert 0.5 < err / np.std(spread) < 2   # 报的误差与重复实验的离散一致


def test_halves_show_a_slow_jump_that_the_errors_miss():
    """几个窗口的后一半停在另一个状态:重叠照样好,前后两半的结果却差得远;没有跳变时两半一致。"""
    lams = np.linspace(0, 1, 6)
    U, dU, _exact = _harmonic(lams, 300.0, 2000)
    r = fe.estimate(U, dU, lams, 300.0, bootstrap=20)
    assert abs(np.diff(r["MBAR_halves_kJmol"])[0]) < 8 * r["MBAR_error_kJmol"] and abs(np.diff(r["TI_halves_kJmol"])[0]) < 8 * r["TI_error_kJmol"]
    for k in (2, 3):
        dU[k][1000:] -= 15.0; U[k][1000:] -= 15.0 * lams
    r = fe.estimate(U, dU, lams, 300.0, bootstrap=20)
    first, second = np.array(r["dU_dlambda_halves_kJmol"])
    assert np.allclose((second - first)[[2, 3]], -15, atol=1) and np.abs((second - first)[[0, 1, 4, 5]]).max() < 1
    assert np.diff(r["TI_halves_kJmol"])[0] == pytest.approx(-6, abs=0.5) and np.diff(r["MBAR_halves_kJmol"])[0] < -3 and "second half of every window" in fe.text(r)
    assert "TI_halves_kJmol" not in fe.estimate([x[:3] for x in U], [x[:3] for x in dU], lams, 300.0, bootstrap=2)   # 太短,分不了


def test_mbar_solves_its_equations_also_for_states_without_samples():
    lams = [0.0, 0.5, 1.0]
    U, _d, exact = _harmonic(lams, 300.0, 3000)
    kt = fe.KB * 300
    u, n = np.concatenate([U[0], U[2]]) / kt, np.array([3000, 0, 3000])
    f, w = fe.mbar(u, n)
    assert np.allclose(w.sum(0), 1, atol=1e-8) and np.allclose((w * n).sum(1), 1, atol=1e-8) and f[2] * kt == pytest.approx(exact, abs=0.3)


def test_correlated_frames_count_less():
    rng, x = np.random.default_rng(1), np.zeros(20000)
    for i in range(1, len(x)):
        x[i] = 0.9 * x[i - 1] + rng.normal()
    assert fe.inefficiency(x) == pytest.approx((1 + 0.9) / (1 - 0.9), rel=0.25) and fe.inefficiency(rng.normal(size=20000)) < 1.2
    assert fe.inefficiency(np.ones(10)) == 1.0


def _spec(tmp_path):
    return {"molink_compose": 1, "components": [{"id": "ml", "manifest": "jax_mlp", "weight": {"parameter": "lam", "default": 0.0}, "instance": {"model_dir": str(tmp_path / "m"), "periodic": True, "force_group": 5}}],
            "system_patches": [{"op": "switch_region_mm", "atoms": REGION, "parameter": "lam"}], "schedule": {"report": 100, "save": 100}}


def test_windows_and_analysis(tmp_path, capsys):
    from molink.cli import main
    ip = tmp_path / "spec.json"
    ip.write_text(json.dumps(_spec(tmp_path)))
    out, lams = tmp_path / "fe", [0.0, 0.25, 0.5, 0.75, 1.0]
    argv = ["fe", "prepare", "--spec", str(ip), "--parameter", "lam", "--lambdas", "0,0.25,0.5,0.75,1", "--every", "50", "--out", str(out)]
    assert main(argv) == 0 and capsys.readouterr().out.count("molink run") == 5
    for k, lam in enumerate(lams):
        s = json.loads((out / f"w{k:02d}" / "spec.json").read_text())
        assert s["components"][0]["weight"]["default"] == s["system_patches"][0]["default"] == lam
        assert s["states"] == {"every": 50, "states": [{"lam": v} for v in lams], "derivatives": {"lam": None}}
    assert main(argv) == 1 and "not empty" in capsys.readouterr().err
    assert main(["fe", "analyze", str(out), "--temperature", "300"]) == 1 and "5 of 5 windows" in capsys.readouterr().err
    U, dU, exact = _harmonic(lams, 300.0, 500)
    for k in range(5):
        (out / f"w{k:02d}" / "run").mkdir()
        head = ["step"] + [f"U_{i}" for i in range(5)] + [f"dU_dlam_{i}" for i in range(5)]
        rows = [",".join([str(50 * (t + 1))] + [repr(float(v)) for v in U[k][t]] + [repr(float(dU[k][t]))] * 5) for t in range(500)]
        (out / f"w{k:02d}" / "run" / "states.csv").write_text("\n".join([",".join(head)] + rows) + "\n")
    assert main(["fe", "analyze", str(out), "--temperature", "300", "--skip", "20"]) == 0 and "MBAR" in capsys.readouterr().out
    r = json.loads((out / "free_energy.json").read_text())
    assert r["frames"] == [480] * 5 and abs(r["MBAR_kJmol"] - exact) < 4 * r["MBAR_error_kJmol"] + 0.05
    for change, msg in ((dict(parameter="mu"), "nothing in the composition uses"), (dict(lambdas=[0.5, 0.5]), "increasing")):
        with pytest.raises(ValueError, match=msg):
            fe.windows(**{**dict(spec=_spec(tmp_path), parameter="lam", lambdas=lams, every=10), **change})
