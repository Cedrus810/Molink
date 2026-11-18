"""步 3 验收:JAXPBSA 入口(临时副本)对照。

A2 的原型 = jaxpbsa tests/test_online_async.py 的
test_real_analyzer_in_child_matches_synchronous_result:同一帧上,
MOLINK 通路(worker 里的 build→analyze)与父进程直接构造的
OnlineMMPBSA.__call__ 逐字段一致(rtol 1e-10)。
另加 ONLINE_PLAN S1 第 2 条的一次性检查:拓扑 PDB 回读后 assign_radii
与原对象一致(换"传文件路径"的主要数值风险)。

需要 jax(父进程同步对照、worker 分析),181 CPU 上跑;不碰 GPU。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from openmm import unit

sys.path.insert(0, "/home/ruigengji/JAXPBSA")  # POC:从 checkout 导入(只读)

from molink.observer.entries.jaxpbsa import build, write_instance_files  # noqa: E402
from molink.observer.manifest_v02 import load_manifest  # noqa: E402
from molink.observer.reporter import ObserverReporter  # noqa: E402

MANIFEST = load_manifest(
    Path(__file__).resolve().parents[2] / "molink" / "observer" / "manifests" / "jaxpbsa_observer.yaml")


class State:
    def __init__(self, coords, time_ps=2.0):
        self.coords, self.time_ps = coords, time_ps

    def getPositions(self, asNumpy=False):
        return unit.Quantity(self.coords, unit.angstrom)

    def getTime(self):
        return unit.Quantity(self.time_ps, unit.picosecond)


def _two_atom_system():
    import openmm as mm
    from openmm import app

    topology, system = app.Topology(), mm.System()
    nonbonded = mm.NonbondedForce()
    for chain_id, charge in (("A", 1.0), ("B", -1.0)):
        residue = topology.addResidue("GLY", topology.addChain(chain_id))
        topology.addAtom("O", app.element.oxygen, residue)
        system.addParticle(16.0)
        nonbonded.addParticle(charge, 0.3, 0.0)
    system.addForce(nonbonded)
    return system, topology, np.array([[0., 0., 0.], [4., 0., 0.]])


def test_pdb_roundtrip_preserves_radii(tmp_path):
    """ONLINE_PLAN S1 第 2 条:assign_radii 在 PDB 回读的 Topology 上与原对象一致。"""
    from jaxpbsa.openmm_io import assign_radii
    from openmm.app import PDBFile

    system, topology, coords = _two_atom_system()
    config = write_instance_files(system, topology, [0, 1], [1], coords,
                                  tmp_path / "files")
    reloaded = PDBFile(config["topology_pdb"]).topology
    a = np.asarray(assign_radii(topology, "mbondi2", atom_indices=[0, 1]))
    b = np.asarray(assign_radii(reloaded, "mbondi2", atom_indices=[0, 1]))
    np.testing.assert_array_equal(a, b)


def test_worker_entry_matches_synchronous_result(tmp_path):
    """A2 原型:MOLINK 通路 vs 父进程直接构造的 OnlineMMPBSA,同一帧逐字段。"""
    from jaxpbsa.online import OnlineMMPBSA
    from jaxpbsa.pb import PBParams

    system, topology, coords = _two_atom_system()
    options = dict(h=1.0, h_lig=None, padding=8.0, sa_k=4, sa_points=32,
                   pb_params=PBParams(precond="jacobi", swin=0.0))
    synchronous = OnlineMMPBSA(system, topology, [0, 1], [1], coords, **options)
    expected = synchronous(coords)

    config = write_instance_files(system, topology, [0, 1], [1], coords,
                                  tmp_path / "files",
                                  analyzer_kwargs=dict(
                                      h=1.0, h_lig=None, padding=8.0, sa_k=4,
                                      sa_points=32,
                                      pb_params=PBParams(precond="jacobi", swin=0.0)))
    instance = {
        "interval_steps": 500,
        "atoms": {"indices": [0, 1]},
        "outputs": {"records": {"path": str(tmp_path / "a2.csv")}},
        "module": {"config": config},
    }
    # build 也要先在父进程里对照一次(文件路径 → 对象这条路)
    analyze = build(config)
    from_probe = analyze(coords)

    with ObserverReporter(MANIFEST, instance=instance,
                          close_timeout=600) as rep:
        rep.report(SimpleNamespace(currentStep=500), State(coords))
    actual = rep.latest_result

    for key, value in expected.items():
        if key == "solver_iters":
            np.testing.assert_allclose(
                [actual["iter_c"], actual["iter_r"], actual["iter_l"]], value,
                rtol=1e-10, atol=0.0, err_msg="worker changed solver_iters")
            continue
        if key == "sa_error":
            continue
        np.testing.assert_allclose(actual[key], value, rtol=1e-10, atol=0.0,
                                   err_msg=f"worker changed {key}")
        np.testing.assert_allclose(from_probe[key], value, rtol=1e-10, atol=0.0,
                                   err_msg=f"in-parent build changed {key}")
    # flag 是入口自己的判定;正常小体系应为 None
    assert actual["flag"] is None or isinstance(actual["flag"], str)
    # 元数据走通了:首帧单位哨兵用的 ref_extent 来自 worker
    assert rep.ref_extent == pytest.approx(synchronous.ref_extent, rel=1e-12)


# --- 验收后修复(2026-11-15,Claude;docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md) ---


def _solvated_like_system():
    """溶质 2 原子 + 1 个溶剂原子(HOH O):溶质只是拓扑的一部分(B1 的场景)。"""
    import openmm as mm
    from openmm import app

    topology, system = app.Topology(), mm.System()
    nonbonded = mm.NonbondedForce()
    for chain_id, charge in (("A", 1.0), ("B", -1.0)):
        residue = topology.addResidue("GLY", topology.addChain(chain_id))
        topology.addAtom("O", app.element.oxygen, residue)
        system.addParticle(16.0)
        nonbonded.addParticle(charge, 0.3, 0.0)
    water = topology.addResidue("HOH", topology.addChain("W"))
    topology.addAtom("O", app.element.oxygen, water)
    system.addParticle(16.0)
    nonbonded.addParticle(0.0, 0.3, 0.0)
    system.addForce(nonbonded)
    return system, topology, np.array([[0., 0., 0.], [4., 0., 0.]])


def test_write_instance_files_on_solute_subset(tmp_path):
    """B1:溶质 ⊂ 拓扑时 write_instance_files 不再抛错;回读拓扑原子数不变、溶质半径逐位相同。"""
    from jaxpbsa.openmm_io.radii import assign_radii
    from openmm.app import PDBFile

    system, topology, ref = _solvated_like_system()
    config = write_instance_files(system, topology, [0, 1], [1], ref, tmp_path / "f")
    reloaded = PDBFile(config["topology_pdb"]).topology
    assert reloaded.getNumAtoms() == topology.getNumAtoms() == 3
    a = np.asarray(assign_radii(topology, "mbondi2", atom_indices=[0, 1]))[[0, 1]]
    b = np.asarray(assign_radii(reloaded, "mbondi2", atom_indices=[0, 1]))[[0, 1]]
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="full_positions_A"):
        write_instance_files(system, topology, [0, 1], [1], ref, tmp_path / "g",
                             full_positions_A=np.zeros((2, 3)))


def test_array_kwargs_and_margin_min_pass_through_files(tmp_path):
    """B2:pilot_coords_A(数组)经 .npy 传给 worker 侧 build,结果与父进程同参数的 OnlineMMPBSA 逐字段相同;
    B6:margin_min 覆盖 flag 阈值,非法值在 build 时报错。"""
    from jaxpbsa.online import OnlineMMPBSA
    from jaxpbsa.pb import PBParams

    system, topology, ref = _solvated_like_system()
    rng = np.random.default_rng(0)
    pilot = ref[None] + rng.normal(0.0, 0.3, size=(4, 2, 3))
    kw = dict(h=1.0, h_lig=None, sa_k=4, sa_points=32,
              pb_params=PBParams(precond="jacobi", swin=0.0))
    expected = OnlineMMPBSA(system, topology, [0, 1], [1], ref, pilot_coords_A=pilot, **kw)(ref)
    config = write_instance_files(system, topology, [0, 1], [1], ref, tmp_path / "f",
                                  analyzer_kwargs=dict(kw, pilot_coords_A=pilot))
    assert config["analyzer_kwargs"]["pilot_coords_A"] == {"npy": str(tmp_path / "f" / "kw_pilot_coords_A.npy")}
    import json
    json.dumps(config)  # 纯 JSON
    actual = build(config)(ref)
    for key, value in expected.items():
        if key in ("solver_iters", "sa_error"):
            continue
        np.testing.assert_allclose(actual[key], value, rtol=1e-10, atol=0.0, err_msg=key)
    flagged = build(dict(config, margin_min=1e3))(ref)
    assert flagged["flag"] and "margin_min" in flagged["flag"]
    with pytest.raises(ValueError, match="margin_min"):
        build(dict(config, margin_min=-1.0))


def test_precision_and_compile_cache_forwarded(tmp_path, monkeypatch):
    """B7 / B8:实例配置记下父进程的 jaxpbsa 精度;build 在 worker 里先 set_precision 再 enable_compilation_cache
    (同原版 _OnlineFactory)。用 monkeypatch 记录调用,不改本进程的全局精度。"""
    import jaxpbsa

    system, topology, ref = _solvated_like_system()
    config = write_instance_files(system, topology, [0, 1], [1], ref, tmp_path / "f",
                                  analyzer_kwargs=dict(h=1.0, h_lig=None, padding=8.0, sa_k=4,
                                                       sa_points=32),
                                  cache_dir=tmp_path / "xla")
    assert config["precision"] == np.dtype(jaxpbsa.dtype()).itemsize * 8
    assert config["cache_dir"] == str(tmp_path / "xla")
    calls = []
    monkeypatch.setattr(jaxpbsa, "set_precision", lambda bits: calls.append(("precision", bits)))
    monkeypatch.setattr(jaxpbsa, "enable_compilation_cache",
                        lambda path=None: calls.append(("cache", path)) or path)
    build(dict(config, precision=64))
    assert calls[:2] == [("precision", 64), ("cache", str(tmp_path / "xla"))]
