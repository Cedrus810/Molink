"""kernelcraft_region 的 openmm_force builder(2026-12-16;用户:"我们今天和明天主要工作是增加功能"):清单校验、
实例 → spec → 力区域计划(不用 GPU、不建 MOLINKForce)。真 OpenMM 端到端在 experiments/2026-12-16_kc_molink_entry。"""
import os

import pytest
import yaml

mm = pytest.importorskip("openmm")
from molink.forces.entries import kernelcraft_region as kr  # noqa: E402

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "molink", "forces", "manifests", "kernelcraft_region.yaml")


def _system(n=8, periodic=False):
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    if periodic:
        s.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        for _ in range(n):
            nb.addParticle(0, 0.1, 0)
        s.addForce(nb)
    return s


def _ops():
    return [{"name": "pull", "type": "cv_bias",
             "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "func": "harmonic", "k": 500.0, "at": 1.5}},
            {"name": "wall", "type": "cv_bias",
             "params": {"kind": "angle", "atoms": {"indices": [1, 2, 3]}, "func": "lower_wall", "k": 50.0, "at": 2.5}}]


def test_manifest_valid():
    from molink.manifest import validate_manifest
    m = yaml.safe_load(open(MANIFEST))
    res = validate_manifest(m, subject="kernelcraft_region")
    assert res.ok, res.summary()
    assert m["adapter"]["options"]["builder"] == "molink.forces.entries.kernelcraft_region:build"


@pytest.mark.parametrize("periodic", [False, True])
def test_export_region(tmp_path, periodic):
    inst = {"operators": _ops(), "base_dir": str(tmp_path), "globals_map": {"pull.at": "pull_at"}}
    region, plan, base = kr.export_region(inst, _system(periodic=periodic))
    assert os.path.isfile(plan) and plan.startswith(str(tmp_path))
    assert region["n_atoms"] == 8 and region["pbc"] is periodic
    assert region["globals"] == ["pull_at"]
    assert [o["name"] for o in region["explain"]["operators"]] == ["pull", "wall"]
    assert open(plan).readline().strip() == "KCREGION 1"


def test_rejects_bad_operator(tmp_path):
    ops = _ops()
    ops[1]["params"]["atoms"] = {"indices": [1, 2]}   # 角度要 3 个原子
    with pytest.raises(ValueError, match="KC-P108"):
        kr.export_region({"operators": ops, "base_dir": str(tmp_path)}, _system())
    with pytest.raises(ValueError, match="operators"):
        kr.export_region({"base_dir": str(tmp_path)}, _system())


def test_table_indices(tmp_path):
    ops = [{"name": "t1", "type": "cv_table_bias",
            "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "lo": 0.5, "hi": 3.0, "periodic": 0, "nx": 20,
                       "table": "zz"}},
           {"name": "t2", "type": "cv_table_bias",
            "params": {"kind": "distance", "atoms": {"indices": [1, 6]}, "lo": 0.5, "hi": 3.0, "periodic": 0, "nx": 10,
                       "table": "aa"}}]
    region, _plan, _ = kr.export_region({"operators": ops, "base_dir": str(tmp_path)}, _system())
    idx = kr.table_indices(region)
    assert set(idx) == {"zz", "aa"} and sorted(idx.values()) == [0, 1]
    assert region["tables"]["zz"]["count"] == 40 and region["tables"]["aa"]["count"] == 20
    order = sorted(region["tables"], key=lambda k: region["tables"][k]["slot"])
    assert [idx[k] for k in order] == [0, 1]


def test_build_needs_module(tmp_path, monkeypatch):
    monkeypatch.delenv("MOLINK_KC_MODULE", raising=False)
    with pytest.raises(ValueError, match="libkernelcraft_module.so"):
        kr.build({"operators": _ops(), "base_dir": str(tmp_path)}, _system())


def test_mass_weights(tmp_path):
    """weights_file = "@mass"(2026-12-16):从 System 取质量写成 .npy;com_distance 先组 A 后组 B。"""
    import numpy as np
    sysm = _system()
    for i in range(8):
        sysm.setParticleMass(i, 1.0 + i)
    ops = [{"name": "c", "type": "cv_bias",
            "params": {"kind": "com_distance", "atoms": {"indices": [0, 1]}, "atoms_b": {"indices": [5, 6, 7]},
                       "weights_file": "@mass", "func": "harmonic", "k": 10.0, "at": 1.0}},
           {"name": "g", "type": "cv_table_bias",
            "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "lo": 0.5, "hi": 3.0,
                       "kind2": "gyration", "atoms2": {"indices": [2, 3, 4]}, "lo2": 0.0, "hi2": 1.0,
                       "weights_file2": "@mass", "periodic": 0, "nx": 5, "ny": 4, "table": "t"}}]
    kr.export_region({"operators": ops, "base_dir": str(tmp_path)}, sysm)
    assert np.array_equal(np.load(tmp_path / "c.weights_file.mass.npy"), [1.0, 2.0, 6.0, 7.0, 8.0])
    assert np.array_equal(np.load(tmp_path / "g.weights_file2.mass.npy"), [3.0, 4.0, 5.0])


def test_cse_auto_uses_calibration(tmp_path, monkeypatch):
    """cse "auto"(2026-12-22,D4):有标定常数时按预测选,不可用时退回按合法性分组;两种都写进计划说明。"""
    def consts(cvg_us):
        k = lambda pts: {"points": pts, "local_bytes": 0, "blocks_per_sm": 4}  # noqa: E731
        return {"model": "piecewise_linear", "n_sm": 68, "t_launch_us": 2.0,
                "kernels": {"cvb": k([[1, 6.0]]), "cvg": k([[1, cvg_us]]), "kick": k([[1, 2.5]]), "kick_drift": k([[1, 3.0]])}}
    out = {}
    for tag, c in (("cheap", consts(7.0)), ("dear", consts(700.0)), ("none", None)):
        monkeypatch.setattr(kr, "_cost_consts", lambda c=c, tag=tag: (c, f"stub {tag}"))
        region, plan, _ = kr.export_region({"operators": _ops(), "base_dir": str(tmp_path), "cse": "auto",
                                            "plan_file": str(tmp_path / f"{tag}.txt")}, _system())
        out[tag] = "kc_tpl_cv_group" in [d["op_name"] for d in region["launches"]]
        assert region["explain_lines"][0] == f"cse auto: stub {tag}" and f"stub {tag}" in open(plan).read()
        assert (len(region["explain_lines"]) > 1) == (c is not None)
    assert out == {"cheap": True, "dear": False, "none": True}
