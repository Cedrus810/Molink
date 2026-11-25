"""任务 5(docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md):jax_mlp 的 openmm_force builder 的配置核对(不用 GPU、不 import jax)。
真 OpenMM 端到端在 experiments/2026-11-25_jaxmlp_base(180)。"""
import json

import pytest

mm = pytest.importorskip("openmm")
from molink.forces.entries import jax_mlp  # noqa: E402
from molink.jaxmlp import force as jforce  # noqa: E402


def _meta(tmp_path, n=3, periodic=False, rcut=0.6, form="edges", globals_=(), defaults=()):
    d = tmp_path / "m"
    d.mkdir()
    meta = {"format": "molink.jaxmlp/1", "form": form, "n_atoms": n, "periodic": periodic,
            "globals": list(globals_), "globals_default": list(defaults)}
    if form == "edges":
        meta["rcut_nm"] = rcut
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "model.pjrt").write_bytes(b"x")
    return str(d)


def _inst(d, periodic=False):
    return {"module": "/nonexistent.so", "pjrt_plugin": "/p.so", "model_dir": d, "periodic": periodic}


def _system(n):
    s = mm.System()
    for _ in range(n):
        s.addParticle(1.0)
    return s


def test_atom_count_mismatch(tmp_path):
    with pytest.raises(ValueError, match="3 atoms.*4"):
        jax_mlp.check(_inst(_meta(tmp_path)), _system(4))


def test_periodic_mismatch(tmp_path):
    with pytest.raises(ValueError, match="periodic"):
        jax_mlp.check(_inst(_meta(tmp_path, periodic=True), periodic=False), _system(3))


def test_existing_nonbonded_cutoff_too_small(tmp_path):
    s = _system(3)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
    nb.setCutoffDistance(0.5)
    for _ in range(3):
        nb.addParticle(0, 0.1, 0)
    s.addForce(nb)
    with pytest.raises(ValueError, match="cutoff 0.5.*0.6"):
        jax_mlp.check(_inst(_meta(tmp_path)), s)


def test_existing_nonbonded_without_cutoff(tmp_path):
    s = _system(3)
    nb = mm.NonbondedForce()  # NoCutoff:OpenMM 不建邻居表
    for _ in range(3):
        nb.addParticle(0, 0.1, 0)
    s.addForce(nb)
    with pytest.raises(ValueError, match="no OpenMM neighbor list"):
        jax_mlp.check(_inst(_meta(tmp_path)), s)


def test_needs_zero_nonbonded(tmp_path):
    assert jax_mlp.check(_inst(_meta(tmp_path)), _system(3))["add_nonbonded"] is True


def test_positions_form_needs_no_nonbonded(tmp_path):
    info = jax_mlp.check(_inst(_meta(tmp_path, form="positions", globals_=["k"], defaults=[1.0])), _system(3))
    assert info["add_nonbonded"] is False


def test_zero_nonbonded_matches_model(tmp_path):
    nb = jforce.zero_nonbonded(3, 0.6, True)
    assert nb.getNumParticles() == 3 and nb.getCutoffDistance().value_in_unit(mm.unit.nanometer) == pytest.approx(0.6)
    assert nb.getNonbondedMethod() == mm.NonbondedForce.CutoffPeriodic
    import openmm.unit as u
    for i in range(3):
        q, _sigma, eps = nb.getParticleParameters(i)
        assert q.value_in_unit(u.elementary_charge) == 0.0 and eps.value_in_unit(u.kilojoule_per_mole) == 0.0


def test_ensure_neighbor_source_adds_once(tmp_path):
    s = _system(3)
    assert jforce.ensure_neighbor_source(s, 0.6, False) is not None
    assert s.getNumForces() == 1
    assert jforce.ensure_neighbor_source(s, 0.6, False) is None  # 已有合格的 NonbondedForce,不再加
    assert s.getNumForces() == 1


def test_missing_meta(tmp_path):
    with pytest.raises(ValueError, match="meta.json"):
        jax_mlp.check(_inst(str(tmp_path)), _system(3))
