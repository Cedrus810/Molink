"""molink.forces：adapter.type = openmm_force 的 force_provider 接入（CONTRACT v0.2 §3.7）。CPU，只用 OpenMM 本体。"""
import copy
import os
import sys
import types

import pytest

openmm = pytest.importorskip("openmm")

from molink.forces import OpenMMForceAdapterError, attach, resolve_builder  # noqa: E402
from molink.manifest import load_manifest, validate_manifest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DPA4_MANIFEST = os.path.join(ROOT, "molink", "forces", "manifests", "dpa4_deepmd.yaml")


@pytest.fixture
def fake_builders(monkeypatch):
    mod = types.ModuleType("molink_test_fake_builders")

    def one(instance, system):
        f = openmm.CustomExternalForce("k*x^2")
        f.addGlobalParameter("k", float(instance.get("k", 1.0)))
        for i in range(system.getNumParticles()):
            f.addParticle(i, [])
        return f

    def two(instance, system):
        return [one(instance, system), openmm.CMMotionRemover()]

    mod.one, mod.two = one, two
    mod.none = lambda instance, system: []
    mod.wrong = lambda instance, system: "not a force"
    monkeypatch.setitem(sys.modules, "molink_test_fake_builders", mod)
    return mod


def _manifest(builder="molink_test_fake_builders:one"):
    m = load_manifest(DPA4_MANIFEST)
    m = copy.deepcopy(m)
    m["name"] = "fake"
    m["adapter"]["options"]["builder"] = builder
    return m


def _system(n=3):
    s = openmm.System()
    for _ in range(n):
        s.addParticle(1.0)
    return s


def test_dpa4_manifest_validates_as_opaque_force_provider():
    res = validate_manifest(load_manifest(DPA4_MANIFEST), subject="dpa4_deepmd")
    assert res.ok, res.summary()
    assert res.demoted_to_opaque  # no side_effects -> opaque (CONTRACT v0.2 §3.1)


def test_attach_single_force_sets_group_and_runs(fake_builders):
    s = _system()
    idx = attach(s, _manifest(), {"force_group": 5, "k": 2.0})
    assert idx == [0]
    f = s.getForce(0)
    assert f.getForceGroup() == 5
    ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions([openmm.Vec3(1.0, 0, 0)] * 3)
    e = ctx.getState(getEnergy=True, groups={5}).getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)
    assert e == pytest.approx(3 * 2.0 * 1.0 ** 2)


def test_attach_list_of_forces(fake_builders):
    s = _system()
    s.addForce(openmm.CMMotionRemover())  # existing force keeps index 0
    assert attach(s, _manifest("molink_test_fake_builders:two"), {}) == [1, 2]


@pytest.mark.parametrize("builder,match", [
    ("molink_test_fake_builders:wrong", "not an openmm.Force"),
    ("molink_test_fake_builders:none", "no Force"),
    ("molink_test_fake_builders:missing", "cannot resolve builder"),
    ("no_colon_here", "module:attr"),
])
def test_attach_rejects_bad_builders(fake_builders, builder, match):
    with pytest.raises(OpenMMForceAdapterError, match=match):
        attach(_system(), _manifest(builder), {})


def test_attach_rejects_bad_group_kind_and_adapter(fake_builders):
    with pytest.raises(OpenMMForceAdapterError, match="force_group"):
        attach(_system(), _manifest(), {"force_group": 32})
    m = _manifest()
    m["adapter"]["type"] = "native_c_abi"
    with pytest.raises(OpenMMForceAdapterError):
        attach(_system(), m, {}, validate=False)
    with pytest.raises(OpenMMForceAdapterError):
        resolve_builder(m)
    m = _manifest()
    m["kind"] = "observer"
    with pytest.raises(OpenMMForceAdapterError, match="force_provider"):
        attach(_system(), m, {}, validate=False)


def test_attach_validates_manifest_first(fake_builders):
    m = _manifest()
    m["timing"] = {"policy": "lagged"}
    with pytest.raises(OpenMMForceAdapterError, match="timing.policy"):
        attach(_system(), m, {})


def test_dpa4_builder_checks_instance_before_importing_plugin(tmp_path):
    from molink.forces.entries import dpa4_deepmd
    s = _system(3)
    with pytest.raises(ValueError, match="'model'"):
        dpa4_deepmd.build({"symbols": ["O", "H", "H"]}, s)
    with pytest.raises(ValueError, match="not found"):
        dpa4_deepmd.build({"model": str(tmp_path / "nope.pt2"), "symbols": ["O", "H", "H"]}, s)
    model = tmp_path / "m.pt2"
    model.write_bytes(b"")
    with pytest.raises(ValueError, match="2 symbols for a System with 3"):
        dpa4_deepmd.build({"model": str(model), "symbols": ["O", "H"], "periodic": True}, s)
    with pytest.raises(ValueError, match="'periodic'"):  # 不从 System 推断（attach 时还没有 Force）
        dpa4_deepmd.build({"model": str(model), "symbols": ["O", "H", "H"]}, s)
    with pytest.raises(ValueError, match="multiplicity"):
        dpa4_deepmd.build({"model": str(model), "symbols": ["O", "H", "H"], "periodic": True, "multiplicity": 0}, s)
    with pytest.raises(ValueError, match="symbols"):
        dpa4_deepmd.build({"model": str(model)}, s)
