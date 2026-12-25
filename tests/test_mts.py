"""多时间步:慢力组只剩"模型 − 区域内 MM",力组分配,轨迹(docs/DESIGN_2026-12-23_MTS.md)。CPU。"""
import json
import os
import shutil

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
from molink import mts  # noqa: E402
from molink.jaxmlp.region import mm_terms_inside  # noqa: E402
from molink.system_patch import SystemPatchError, _region_copy, apply_patches  # noqa: E402
from test_free_energy import REGION, _positions, _system  # noqa: E402

SUB = {"op": "subtract_region_mm", "atoms": REGION, "force_group": 5}


def _model(s, method="PME", switch=True):
    """模型的替身:区域内 MM 的 1.03 倍。要有排斥:没有的话极小化会把原子叠在一起,那里 MM 的力极大,快慢两组抵消不掉。"""
    [s.addForce(f) for f in _region_copy(_system(method, switch), "model", REGION, "1.03", lambda f: None, "model:", 5)]
    return s


def _context(s, x, it):
    c = mm.Context(s, it, mm.Platform.getPlatformByName("Reference")); c.setPositions(x)
    return c


def _ef(c, **kw):
    st = c.getState(getEnergy=True, getForces=True, **kw)
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


def test_slow_group_is_the_model_minus_the_mm_inside():
    x = _positions()
    split, plain = _system(), _system()
    rec = apply_patches(split, [SUB])["results"][0]
    assert {a["name"].split(":")[1]: a["terms"] for a in rec["added"]} == {"bonds": 5, "angles": 4, "torsions": 3, "rb_torsions": 1, "nonbonded": 6}
    apply_patches(plain, [{"op": "mask_region_bonded", "atoms": REGION}, {"op": "add_nonbonded_exclusions", "atoms": REGION, "on_conflict": "zero"}])
    a, b, full = (_context(_model(s), x, mm.VerletIntegrator(0.001)) for s in (split, plain, _system()))
    (ea, fa), (eb, fb) = _ef(a), _ef(b)
    assert ea == pytest.approx(eb, abs=1e-6 * abs(eb)) and np.abs(fa - fb).max() < 1e-6 * np.abs(fb).max()   # 总势与通常的 ML/MM 相同
    (e0, f0), (e1, f1) = _ef(a, groups={0}), _ef(full, groups={0})
    assert e0 == pytest.approx(e1, rel=1e-12) and np.allclose(f0, f1)   # 快力组 = 完整的 MM
    out = np.setdiff1d(np.arange(len(x)), REGION)
    assert not _ef(a, groups={5})[1][out].any()
    assert mm_terms_inside(split, REGION) == {"bonded": {}, "nonbonded_pairs": 0, "constraints": 0}
    assert mm_terms_inside(_system(), REGION)["bonded"]
    with pytest.raises(SystemPatchError, match="already holds"):
        apply_patches(_system(), [{**SUB, "force_group": 0}])
    with pytest.raises(SystemPatchError, match="already subtracted"):
        apply_patches(_system(), [SUB, SUB])


def _pair():
    """同一个 λ 的两种写法:(switch_region_mm + λ·模型, subtract_region_mm(λ) + λ·模型);模型在组 5。"""
    out = []
    for patch in ({"op": "switch_region_mm", "atoms": REGION, "parameter": "lam", "default": 0.4}, {**SUB, "parameter": "lam", "default": 0.4}):
        s = _system(); apply_patches(s, [patch])

        def setup(f):
            f.addGlobalParameter("lam", 0.4); f.addEnergyParameterDerivative("lam")
        [s.addForce(f) for f in _region_copy(_system(), "model", REGION, "1.03*lam", setup, "model:", 5)]
        out.append(s)
    return out


def test_lambda_in_the_slow_group_is_the_same_potential_as_the_switch():
    from molink.forces.states import States
    x = _positions()
    a, b = (_context(s, x, mm.VerletIntegrator(0.001)) for s in _pair())
    assert a.getParameter("lam") == b.getParameter("lam") == 0.4
    e_mm, f_mm = _ef(_context(_system(), x, mm.VerletIntegrator(0.001)))
    for lam in (0.0, 0.3, 1.0):
        a.setParameter("lam", lam), b.setParameter("lam", lam)
        (ea, fa), (eb, fb) = _ef(a), _ef(b)
        assert ea == pytest.approx(eb, abs=1e-6 * abs(e_mm)) and np.abs(fa - fb).max() < 1e-6 * np.abs(f_mm).max()
        (e0, f0), (e5, f5) = _ef(b, groups={0}), _ef(b, groups={5})
        assert e0 == pytest.approx(e_mm, rel=1e-12) and np.allclose(f0, f_mm)   # 快力组在每个 λ 都是完整的 MM
        if lam == 0:
            assert e5 == 0 and not f5.any()
    lams = [{"lam": v} for v in (0.0, 0.5, 1.0)]
    ra, rb = (States(c, lams, ["lam"]).evaluate() for c in (a, b))
    assert np.allclose(ra["energies"], rb["energies"], rtol=1e-6) and np.allclose(ra["derivatives"]["lam"], rb["derivatives"]["lam"], rtol=1e-6)
    s = _system(); rec = apply_patches(s, [{**SUB, "parameter": "lam", "default": 0.4}])["results"][0]
    assert (rec["parameter"], rec["default"]) == ("lam", 0.4) and "parameter" not in apply_patches(_system(), [SUB])["results"][0]
    for bad, msg in (({"default": 0.5}, "needs parameter"), ({"parameter": "a b"}, "must be a name"), ({"parameter": "lam", "default": "x"}, "must be a number")):
        with pytest.raises(SystemPatchError, match=msg):
            apply_patches(_system(), [{**SUB, **bad}])


def test_groups_and_bad_input():
    s = _system(); apply_patches(s, [SUB]); _model(s); s.addForce(mm.CMMotionRemover()); s.addForce(mm.MonteCarloBarostat(1.0, 300.0))
    nb, = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)]
    nb.setReciprocalSpaceForceGroup(3)
    assert sorted(mts.groups(s)) == [0, 3, 5] and mts.plan(s, 5, 4) == [(5, 1), (0, 4), (3, 4)] and mts.plan(s, [3, 5], 2) == [(3, 1), (5, 1), (0, 2)]
    for kw, msg in ((dict(slow=[7]), "slow must list"), (dict(slow=[]), "slow must list"), (dict(slow=[0, 3, 5]), "nothing is left"), (dict(every=0), "every must be"),
                    (dict(step_ps=0), "step_ps"), (dict(temperature=300), "together")):
        with pytest.raises(ValueError, match=msg):
            mts.integrator(s, **{**dict(slow=[5], every=2, step_ps=0.001), **kw})
    assert mts.integrator(s, [5], 2, 0.001, 300, 1.0).getStepSize()._value == pytest.approx(0.002)


def test_energy_is_conserved_and_the_slow_group_runs_less_often():
    """小步长下与 Verlet 的轨迹一致;慢力每个外步只算一次时总能量照样守恒。"""
    x = _positions()
    s = _system("NoCutoff", False); apply_patches(s, [SUB]); _model(s, "NoCutoff", False)
    c = _context(s, x, mm.VerletIntegrator(1e-3)); mm.LocalEnergyMinimizer.minimize(c, 1.0, 200)
    x = c.getState(getPositions=True).getPositions(asNumpy=True)
    v = np.random.default_rng(0).normal(0, 0.3, x._value.shape)

    def run(it, steps):
        c = _context(s, x, it); c.setVelocities(v)
        E = []
        for _ in range(20):
            it.step(steps // 20)
            st = c.getState(getEnergy=True, getPositions=True)
            E.append(st.getPotentialEnergy()._value + st.getKineticEnergy()._value)
        return np.asarray(st.getPositions(asNumpy=True)._value), np.array(E), st.getKineticEnergy()._value
    a, _e, _k = run(mts.integrator(s, [5], 1, 1e-4), 200)
    b, _e, _k = run(mts.integrator(s, [5], 4, 1e-4), 40)   # 只有 40 个外步:20 段 × 2
    x4 = run(mts.integrator(s, [5], 4, 1e-4), 60)[0]
    moved = np.abs(a - np.asarray(x._value)).max()
    c1 = _context(s, x, mts.integrator(s, [5], 1, 1e-4)); c1.setVelocities(v); c1.getIntegrator().step(160)
    same = np.asarray(c1.getState(getPositions=True).getPositions(asNumpy=True)._value)
    assert np.abs(b - same).max() < 1e-3 * moved and np.abs(x4 - same).max() > 1e-2 * moved   # 同样的 16 fs 一致;多走一段就不同
    _x, E, kin = run(mts.integrator(s, [5], 2, 5e-4), 400)
    assert np.ptp(E) < 0.05 * kin


# ---- molink run 的 mts 段(2026-12-24)----

def model_force(instance, system):
    return [f for f in _region_copy(_system("NoCutoff", False), "model", REGION, "1.03", lambda f: None, "model:", 5)]


_START = []


def driver(manifest, instance, **extra):
    if not _START:   # 极小化过的起点
        c = _context(_system("NoCutoff", False), _positions(), mm.VerletIntegrator(1e-3)); mm.LocalEnergyMinimizer.minimize(c, 1.0, 200)
        _START.append(np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value))
    return {"system": _system("NoCutoff", False), "positions": _START[0], "platform": "Reference", "temperature": 300.0, "seed": 3, **extra}


def driver_with_integrator(manifest, instance):
    return driver(manifest, instance, integrator=mm.VerletIntegrator(5e-4))


MTS = {"slow": [5], "every": 2, "step_ps": 0.0005}


def _run(tmp_path, out, steps, drv="driver", patches=(SUB,), **top):
    """写配置、跑 `molink run`。model 组件的力在组 5。"""
    from molink import compose
    from molink.cli import main
    with open(os.path.join(compose.MANIFESTS, "demo_harmonic.yaml"), encoding="utf-8") as fh:
        (tmp_path / "model.yaml").write_text(fh.read().replace("name: demo_harmonic", "name: model").replace("molink.forces.entries.demo_harmonic:build", "test_mts:model_force"))
    spec = {"molink_compose": 1, "schedule": {"report": 10, "save": 40}, "system_patches": list(patches), "mts": MTS,
            "components": [{"id": "ml", "manifest": str(tmp_path / "model.yaml"), "instance": {"force_group": 5}}], **top}
    (tmp_path / "spec.json").write_text(json.dumps({k: v for k, v in spec.items() if v is not None}))
    return main(["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", str(tmp_path / "spec.json"),
                 "--driver", f"test_mts:{drv}", "--total-steps", str(steps), "--out", str(tmp_path / out)])


def _files(d):
    return {f.name: f.read_bytes() for f in d.iterdir()}


def test_run_is_the_same_as_a_script(tmp_path, capsys):
    assert _run(tmp_path, "a", 60) == 0
    text = capsys.readouterr().out
    assert "1 step = 2 inner steps of 0.5 fs = 1 fs (MTSIntegrator); group 5 x1: subtracted_mm:" in text and "group 0 x2: NonbondedForce" in text
    b = driver(None, None); s = b["system"]; apply_patches(s, [SUB]); [s.addForce(f) for f in model_force(None, s)]
    c = _context(s, b["positions"], mts.integrator(s, **MTS)); c.setVelocitiesToTemperature(300.0, 3); want = []
    for k in range(1, 7):
        c.getIntegrator().step(10); st = c.getState(getEnergy=True)
        want.append((10 * k, round(st.getTime()._value, 6), st.getPotentialEnergy()._value, st.getKineticEnergy()._value, 20 * k))
    head, *rows = [r.split(",") for r in (tmp_path / "a" / "energies.csv").read_text().splitlines()]
    assert head[-1] == "inner_step" and len(head) == 7
    assert [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), int(r[6])) for r in rows] == want
    meta = json.loads((tmp_path / "a" / "run.json").read_text())
    assert meta["step_size_ps"] == pytest.approx(0.001) and [(g["group"], g["evaluations_per_step"]) for g in meta["mts"]["groups"]] == [(5, 1), (0, 2)]


@pytest.mark.parametrize("bath", [{}, {"temperature": 300.0, "friction": 1.0}])
def test_run_resumes_off_the_save_grid_and_refuses_changes(tmp_path, capsys, bath):
    m = {**MTS, **bath}
    assert _run(tmp_path, "b", 30, mts=m) == 0   # 30 不是保存步
    before = _files(tmp_path / "b"); shutil.copytree(tmp_path / "b", tmp_path / "c"); capsys.readouterr()
    for change, said in (({**m, "every": 3}, "integrator.every"), ({**m, "step_ps": 0.00025}, "integrator.outer_step_ps"), ({**m, "slow": [0]}, "integrator.groups"),
                         ({**MTS, "temperature": 310.0, "friction": 1.0}, "integrator.temperature")):
        assert _run(tmp_path, "b", 60, mts=change) == 1
        assert said in capsys.readouterr().err and _files(tmp_path / "b") == before
    assert _run(tmp_path, "b", 60, mts=None, drv="driver_with_integrator") == 1 and _files(tmp_path / "b") == before   # 换回 driver 的积分器
    assert _run(tmp_path, "b", 60, mts=m) == 0 and _run(tmp_path, "c", 60, mts=m) == 0
    rows = (tmp_path / "b" / "energies.csv").read_text()
    assert rows == (tmp_path / "c" / "energies.csv").read_text() and [r.split(",")[0] for r in rows.splitlines()[1:]] == ["10", "20", "30", "40", "50", "60"]
    if not bath:   # 与不中断的一次相同;Langevin 的随机数种子每次开跑不同,只比上面两次续跑
        assert _run(tmp_path, "a", 60, mts=m) == 0
        assert rows == (tmp_path / "a" / "energies.csv").read_text()
        events = [(tmp_path / d / "events.csv").read_text().replace("30,save,unscheduled(end)\n", "") for d in "ab"]
        assert events[0] == events[1]


def test_run_refuses_two_integrators_or_none(tmp_path, capsys):
    assert _run(tmp_path, "x", 20, drv="driver_with_integrator") == 2 and "only one of them" in capsys.readouterr().err
    assert _run(tmp_path, "x", 20, mts=None) == 2 and "integrator" in capsys.readouterr().err
    assert _run(tmp_path, "x", 20, mts={**MTS, "slow": [7]}) == 2 and "slow must list force groups of the System [0, 5]" in capsys.readouterr().err
    assert _run(tmp_path, "x", 20, mts={**MTS, "evry": 2}) == 2 and "mts: needs" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()
    assert _run(tmp_path, "y", 20, mts=None, drv="driver_with_integrator") == 0   # 没写 mts 时照旧
    assert (tmp_path / "y" / "energies.csv").read_text().startswith("step,time_ps,potential_kJmol,kinetic_kJmol,total_kJmol,module_kJmol\n")
    assert "integrator" not in json.loads((tmp_path / "y" / "identity.json").read_text())


def lambda_force(instance, system):
    def setup(f):
        f.addGlobalParameter("lam", instance["globals"]["lam"]); f.addEnergyParameterDerivative("lam")
    return _region_copy(_system("NoCutoff", False), "model", REGION, "1.03*lam", setup, "model:", 5)


def test_a_free_energy_window_runs_with_two_time_steps(tmp_path):
    """molink fe prepare 的窗口配置带 mts:跑、续跑,states.csv 是全部 λ 的总能量。"""
    from molink import compose, free_energy
    from molink.cli import main
    with open(os.path.join(compose.MANIFESTS, "demo_harmonic.yaml"), encoding="utf-8") as fh:
        (tmp_path / "model.yaml").write_text(fh.read().replace("name: demo_harmonic", "name: model").replace("molink.forces.entries.demo_harmonic:build", "test_mts:lambda_force"))
    spec = {"molink_compose": 1, "schedule": {"report": 10, "save": 40}, "system_patches": [{**SUB, "parameter": "lam"}], "mts": MTS,
            "components": [{"id": "ml", "manifest": str(tmp_path / "model.yaml"), "instance": {"force_group": 5, "globals": {"lam": 0.0}}}]}
    dirs = free_energy.prepare(spec, "lam", [0.0, 0.5, 1.0], 10, str(tmp_path / "fe"))
    w = json.loads(open(os.path.join(dirs[1], "spec.json")).read())
    assert w["system_patches"][0]["default"] == w["components"][0]["instance"]["globals"]["lam"] == 0.5 and w["mts"]["every"] == 2
    for steps in (30, 60):
        assert main(["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", os.path.join(dirs[1], "spec.json"),
                     "--driver", "test_mts:driver", "--total-steps", str(steps), "--out", os.path.join(dirs[1], "run")]) == 0
    run = tmp_path / "fe" / "w01" / "run"
    U, dU = free_energy._table(str(run / "states.csv"), "lam", 1)
    E = [float(r.split(",")[2]) for r in (run / "energies.csv").read_text().splitlines()[1:]]
    assert len(U) == 6 and np.allclose(U[:, 1], E, rtol=1e-9) and np.allclose(U[:, 2] - U[:, 0], dU, rtol=1e-6)   # 对 λ 是线性的


def test_notes_on_groups_that_do_not_run_together():
    ml = {"id": "ml", "manifest": "jax_mlp", "instance": {"force_group": 5}}
    m = mts.parse(MTS)
    assert mts.notes(m, [ml], [SUB]) == []
    assert "without subtract_region_mm" in mts.notes(m, [ml], [])[0]
    assert "is not slow" in mts.notes({**m, "slow": [0]}, [ml], [SUB])[0]
    assert "no component" in mts.notes(m, [{**ml, "instance": {}}], [SUB])[0]


def test_the_slow_group_is_evaluated_once_per_outer_step():
    if not hasattr(mm, "PythonForce"):
        pytest.skip("needs openmm.PythonForce")
    s, hits = _system("NoCutoff", False), {0: 0, 5: 0}
    for g in hits:
        def zero(state, g=g):
            hits[g] += 1
            return 0.0, np.zeros((s.getNumParticles(), 3))
        f = mm.PythonForce(zero); f.setForceGroup(g); s.addForce(f)
    c = _context(s, driver(None, None)["positions"], mts.integrator(s, [5], 4, 1e-4)); c.getIntegrator().step(1); a = dict(hits); c.getIntegrator().step(50)
    assert (hits[5] - a[5], hits[0] - a[0]) == (50, 250)   # Reference 换力组后不留旧的力:快力每个外步多算一次
