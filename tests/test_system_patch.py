"""声明式 System 补丁(2026-12-22,F4,验收 E1 / E2)。Reference 平台。"""
import json
import os

import numpy as np
import pytest
import yaml

mm = pytest.importorskip("openmm")
from molink.system_patch import SystemPatchError, apply_patches  # noqa: E402

N, REGION = 24, list(range(0, 10))
rng = np.random.default_rng(1)
POS = np.stack([0.15 * np.arange(N), 0.08 * (np.arange(N) % 2), 0.05 * (np.arange(N) % 3)], 1) + rng.normal(scale=0.004, size=(N, 3))


def _system(exceptions14=True, custom_nb=True):
    """一条链:键、角、周期二面角、RB、CMAP、非键(PME 之外的 CutoffPeriodic)、自定义非键;各力一个力组。"""
    s = mm.System()
    for _ in range(N):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(5, 0, 0), mm.Vec3(0, 5, 0), mm.Vec3(0, 0, 5))
    b, a, t, rb, cm = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce(), mm.RBTorsionForce(), mm.CMAPTorsionForce()
    cm.addMap(6, [float(v) for v in np.sin(np.arange(36.0))])
    nb, cn = mm.NonbondedForce(), mm.CustomNonbondedForce("0.1/r^3")
    nb.setNonbondedMethod(nb.PME)
    nb.setCutoffDistance(1.2)
    cn.setNonbondedMethod(cn.CutoffPeriodic)
    cn.setCutoffDistance(1.2)
    for i in range(N):
        nb.addParticle(0.3 * (-1) ** i, 0.3, 0.4)
        cn.addParticle([])
        if i + 1 < N:
            b.addBond(i, i + 1, 0.16, 5000.0)
        if i + 2 < N:
            a.addAngle(i, i + 1, i + 2, 2.0, 200.0)
        if i + 3 < N:
            t.addTorsion(i, i + 1, i + 2, i + 3, 2, 0.3, 3.0)
            rb.addTorsion(i, i + 1, i + 2, i + 3, 1.0, 0.5, 0.2, 0.1, 0.0, 0.3)
        if i + 4 < N:
            cm.addTorsion(0, i, i + 1, i + 2, i + 3, i + 1, i + 2, i + 3, i + 4)
        for d in (1, 2, 3):
            if i + d < N and (d < 3 or exceptions14):
                nb.addException(i, i + d, *((0.0, 1.0, 0.0) if d < 3 else (-0.04, 0.3, 0.2)))
                cn.addExclusion(i, i + d)
    for g, f in enumerate([b, a, t, rb, cm, nb] + ([cn] if custom_nb else [])):
        f.setForceGroup(g)
        s.addForce(f)
    return s


def _energies(s, pos=POS):
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(pos)
    return {g: c.getState(getEnergy=True, groups={g}).getPotentialEnergy()._value for g in range(s.getNumForces())}


def _only(s, keep):
    """只留 keep(谓词)里的键项,其余删掉:对照用的独立实现。"""
    out = mm.System()
    for i in range(N):
        out.addParticle(12.0)
    b, a, t = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce()
    for k in range(s.getForce(0).getNumBonds()):
        q = s.getForce(0).getBondParameters(k)
        if keep(q[:2]):
            b.addBond(*q)
    for k in range(s.getForce(1).getNumAngles()):
        q = s.getForce(1).getAngleParameters(k)
        if keep(q[:3]):
            a.addAngle(*q)
    for k in range(s.getForce(2).getNumTorsions()):
        q = s.getForce(2).getTorsionParameters(k)
        if keep(q[:4]):
            t.addTorsion(*q)
    for g, f in enumerate((b, a, t)):
        f.setForceGroup(g)
        out.addForce(f)
    return out


@pytest.mark.parametrize("mode", ["internal", "touching"])
def test_mask_bonded_removes_exactly_the_region(mode):
    s, ref = _system(), _system()
    rec = apply_patches(s, [{"op": "mask_region_bonded", "atoms": REGION, "mode": mode}])
    inside = (lambda at: all(i in REGION for i in at)) if mode == "internal" else (lambda at: any(i in REGION for i in at))
    want, got, full = _energies(_only(ref, lambda at: not inside(at))), _energies(s), _energies(ref)
    for g in (0, 1, 2):
        assert got[g] == want[g] and got[g] != full[g]        # 区外能量逐位不变
    assert got[5] == full[5] and got[6] == full[6]            # 非键不动
    m = {x["type"]: len(x["terms"]) for x in rec["results"][0]["masked"]}
    k = {"internal": (9, 8, 7, 7, 6), "touching": (10, 10, 10, 10, 10)}[mode]
    assert tuple(m[t] for t in ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "RBTorsionForce", "CMAPTorsionForce")) == k
    json.dumps(rec)
    # 只有区域原子的体系:键项能量归零
    if mode == "internal":
        far = POS.copy()
        far[REGION] += rng.normal(scale=0.01, size=(len(REGION), 3))   # 区内形变只影响跨边界的项
        assert _energies(s, far)[0] == pytest.approx(_energies(_only(ref, lambda at: not inside(at)), far)[0], abs=0)


def test_exclusions_remove_the_region_pairs():
    s, ref = _system(), _system()
    with pytest.raises(SystemPatchError, match="7 non-zero exceptions inside the region"):
        apply_patches(s, [{"op": "add_nonbonded_exclusions", "atoms": REGION}])
    assert mm.XmlSerializer.serialize(s) == mm.XmlSerializer.serialize(ref)      # 不通过时一点没改
    (r,) = apply_patches(s, [{"op": "add_nonbonded_exclusions", "atoms": REGION, "on_conflict": "zero"}])["results"]
    assert r["pairs"] == 45 and r["forces"][0] == {"force": 5, "type": "NonbondedForce", "added": 21, "zeroed": 7, "already": 17}
    assert r["forces"][1]["added"] == 21
    # E(补丁后) = E(原) − E(只有区域内原子对);区内对能量用"区外粒子参数清零"的副本算不了 PME,所以用截断法体系核对
    for f in (s.getForce(5), ref.getForce(5)):
        f.setNonbondedMethod(f.CutoffPeriodic)
        f.setReactionFieldDielectric(1.0)
    e, e0, pair = _energies(s), _energies(ref), [0.0, 0.0]
    nb = ref.getForce(5)
    exc = {tuple(sorted(nb.getExceptionParameters(k)[:2])): [x._value for x in nb.getExceptionParameters(k)[2:]] for k in range(nb.getNumExceptions())}
    for i in REGION:
        for j in REGION[i + 1:]:
            r_ = float(np.linalg.norm(POS[i] - POS[j]))
            q, sig, eps = exc.get((i, j), [0.09 * (-1) ** (i + j), 0.3, 0.4])
            if r_ < 1.2 or (i, j) in exc:
                x = (sig / r_) ** 6
                pair[0] += 138.93545764438198 * q / r_ + 4 * eps * (x * x - x)
            if r_ < 1.2 and (i, j) not in exc:
                pair[1] += 0.1 / r_ ** 3
    # epsilon_rf = 1 时反应场仍有 k_rf、c_rf 项:只作用于非 exception 对,这里比两份体系的差
    k_rf, c_rf = (1 / 1.2 ** 3) * (1 - 1) / (2 + 1), (1 / 1.2) * 3 / (2 + 1)
    for i in REGION:
        for j in REGION[i + 1:]:
            r_ = float(np.linalg.norm(POS[i] - POS[j]))
            if (i, j) not in exc and r_ < 1.2:
                pair[0] += 138.93545764438198 * 0.09 * (-1) ** (i + j) * (k_rf * r_ * r_ - c_rf)
    assert e0[5] - e[5] == pytest.approx(pair[0], rel=1e-9) and e0[6] - e[6] == pytest.approx(pair[1], rel=1e-9)
    (r2,) = apply_patches(s, [{"op": "add_nonbonded_exclusions", "atoms": REGION}])["results"]   # 再做一遍:没有可加的
    assert r2["forces"][0]["added"] == 0 and r2["forces"][0]["already"] == 45


def test_forces_it_cannot_handle_are_not_skipped_silently():
    s = _system()
    c = mm.CustomBondForce("r")
    c.addBond(2, 5)
    s.addForce(c)
    gb = mm.GBSAOBCForce()
    for _ in range(N):
        gb.addParticle(0, 0.1, 1)
    s.addForce(gb)
    for patch, needle in (({"op": "mask_region_bonded"}, r"CustomBondForce.*1 terms in the region"),
                          ({"op": "add_nonbonded_exclusions", "on_conflict": "zero"}, "GBSAOBCForce"),
                          ({"op": "mask_region_bonded", "force_types": ["HarmonicBondForce"], "ignore": ["CustomBondForce"]}, "neither in")):
        with pytest.raises(SystemPatchError, match=needle):
            apply_patches(s, [{**patch, "atoms": REGION}])
    rec = apply_patches(s, [{"op": "mask_region_bonded", "atoms": REGION, "ignore": ["CustomBondForce"]}])
    assert rec["results"][0]["ignored"] == {"7 CustomBondForce": 1}
    s2 = _system(exceptions14=False)
    nb = s2.getForce(5)
    nb.addGlobalParameter("lam", 0.0)
    nb.addExceptionParameterOffset("lam", 0, 0.5, 0.0, 0.0)
    with pytest.raises(SystemPatchError, match="parameter offsets"):
        apply_patches(s2, [{"op": "add_nonbonded_exclusions", "atoms": REGION}])


def test_force_groups():
    s = _system()
    rec = apply_patches(s, [{"op": "assign_force_groups", "mapping": {"NonbondedForce": 12, "0": 13}}])
    assert rec["results"][0]["groups"] == {"0": [0, 13], "5": [5, 12]} and s.getForce(5).getForceGroup() == 12
    with pytest.raises(SystemPatchError, match="group 13 of force 5 .* is also the group of 0"):
        apply_patches(s, [{"op": "assign_force_groups", "mapping": {"NonbondedForce": 13}}])
    apply_patches(s, [{"op": "assign_force_groups", "mapping": {"NonbondedForce": 13}, "allow_shared": True}])
    for bad, needle in (({"nope": 1}, "0 forces match"), ({"0": 32}, r"\[0, 31\]"), ({"0": 20, "HarmonicBondForce": 21}, "named twice")):
        with pytest.raises(SystemPatchError, match=needle):
            apply_patches(s, [{"op": "assign_force_groups", "mapping": bad}])


@pytest.fixture()
def replacement(tmp_path):
    """demo_harmonic 的清单,加上 / 不加 physics.displaces。"""
    from molink.compose import MANIFESTS
    m = yaml.safe_load(open(os.path.join(MANIFESTS, "demo_harmonic.yaml")))
    paths = {}
    for tag, dis in (("plain", None), ("nonbonded", ["NonbondedForce"])):
        q = {**m, "name": f"demo_{tag}", "physics": {**m["physics"], **({"displaces": dis} if dis else {})}}
        paths[tag] = str(tmp_path / f"{tag}.yaml")
        yaml.safe_dump(q, open(paths[tag], "w"))
    return paths


def test_replace_force_needs_the_module_to_say_so(replacement):
    s = _system()
    xml = mm.XmlSerializer.serialize(s)
    p = lambda tag, **kw: [{"op": "replace_force", "target_type": "NonbondedForce",  # noqa: E731
                            "replacement": {"manifest": replacement[tag], "instance": {"k": 50.0}}, **kw}]
    with pytest.raises(SystemPatchError, match="HI-PLG-003 module 'demo_plain' does not declare that it replaces NonbondedForce"):
        apply_patches(s, p("plain"))
    # 后面的补丁不通过时,前面的也不留下
    with pytest.raises(SystemPatchError, match="patch 1: assign_force_groups"):
        apply_patches(s, p("nonbonded") + [{"op": "assign_force_groups", "mapping": {"nope": 1}}])
    assert mm.XmlSerializer.serialize(s) == xml
    rec = apply_patches(s, p("nonbonded"))
    (r,) = rec["results"]
    assert r["removed"] == {"force": 5, "type": "NonbondedForce", "name": "NonbondedForce", "force_group": 5}
    assert r["added"] == [6] and s.getForce(6).getForceGroup() == 5 and s.getNumForces() == 7
    assert "NonbondedForce" not in [f["type"] for f in rec["forces_after"]]
    two = _system()
    two.addForce(mm.HarmonicBondForce())
    with pytest.raises(SystemPatchError, match="2 forces match"):
        apply_patches(two, [{**p("nonbonded")[0], "target_type": "HarmonicBondForce"}])


def test_molink_run_applies_records_and_checks_patches(tmp_path, capsys):
    """`molink run` 的组合配置:补丁先执行,写 system_patch.json;补丁变了拒绝续跑;补丁不合法时不开跑。"""
    from molink import compose
    from molink.cli import main
    spec = {"molink_compose": 1, "schedule": {"report": 20, "save": 40},
            "system_patches": [{"op": "mask_region_bonded", "atoms": [0, 1, 2]}],
            "components": [{"id": "a", "manifest": "demo_harmonic", "instance": {"k": 100.0, "force_group": 3}}]}
    ip, out = tmp_path / "spec.json", str(tmp_path / "out")
    argv = ["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", str(ip),
            "--driver", "molink.runtime.demo:build_force_provider_md", "--out", out]
    ip.write_text(json.dumps(spec))
    assert main(argv + ["--total-steps", "40"]) == 0
    rec = json.load(open(os.path.join(out, "system_patch.json")))
    assert rec["results"][0]["masked"][0]["terms"] == [0, 1]
    assert json.load(open(os.path.join(out, "identity.json")))["system_patch"] == rec["results"]
    assert main(argv + ["--total-steps", "80"]) == 0
    ip.write_text(json.dumps({**spec, "system_patches": [{"op": "mask_region_bonded", "atoms": [0, 1]}]}))
    assert main(argv + ["--total-steps", "120"]) == 1
    assert "system_patch" in capsys.readouterr().err
    ip.write_text(json.dumps({**spec, "system_patches": [{"op": "melt"}]}))
    assert main(argv + ["--total-steps", "120"]) == 2
