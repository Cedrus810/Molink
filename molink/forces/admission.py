"""force_provider 的 HamiltonianIR 准入（H2；physics/hamiltonianir/docs/adr/ADR-008-force-provider-admission.md）。

用户 2026-12-07 对 ADR-008 草稿答"可以做起来"。和 observer 的 H1（molink/observer/admission.py）同一套做法：
实例配置写了 `admission` 块才查；不写就照常跑，结果标 `{"status": "not_admitted"}`（用户 2026-11-18 选 A，查登记可选）。

    "admission": {
      "registry":    登记目录（ADR-007），
      "declaration": force_provider 声明 JSON（schema 0.3；config 留空，运行时按下面的规则填），
      "system_xml":  MD 侧 System（不含本模块的力）的 XML，
      "structure":   结构文件（pdb/cif；原子名与初始坐标，oracle 在这组坐标上求值），
      "evaluate_on": {"platform": "CUDA", "properties": {"Precision": "mixed"}}（oracle 建 Context 用；默认 Reference）
    }

声明的 config 由 admission_config() 生成：实例（去掉 admission 与 force_group）、manifest 路径、system_xml、
evaluate_on，以及 builder 所在模块可选提供的 `admission_files(instance) -> [文件路径]`（模型文件；登记按 ADR-007
记 {path, size}，变了阻断）。准入与运行前核对用同一个函数生成，所以两边逐字段可比。

求值器工厂 evaluator(config) 是声明的 entry_point（"molink.forces.admission:evaluator"）：用 builder 把模块的
Force 加进一个只有粒子、没有其他力的 System 副本，在 evaluate_on 上建 Context，返回
fn(positions (N,3) nm, box (3,3) nm | None) -> (能量 kJ/mol, 力 (N,3) kJ/mol/nm)。
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

from molink.observer.admission import AdmissionRefused, _HIR_SRC

ENTRY_POINT = "molink.forces.admission:evaluator"
_LAST_LOADED: dict = {}  # 2026-12-16 (P1.4): loaded_identity of the last evaluator Context (admit() puts it in the report)
_KEYS = ("registry", "declaration", "system_xml", "structure")

__all__ = ["ENTRY_POINT", "AdmissionRefused", "admission_config", "evaluator", "load_declaration", "admit",
           "check_force_admission"]


def _hir():
    try:
        import hamiltonianir  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(_HIR_SRC))
    import hamiltonianir.plugins as plugins
    from hamiltonianir.hir.schema import PhysicalSystemDoc
    from hamiltonianir.importers.openmm_system import import_openmm_system
    return plugins, PhysicalSystemDoc, import_openmm_system


def _load_manifest(path: str) -> dict:
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def _block(instance: dict) -> dict:
    block = instance.get("admission")
    missing = [k for k in _KEYS if not (block or {}).get(k)]
    if missing:
        raise ValueError(f"instance admission 块缺 {missing}（需要 {list(_KEYS)}）")
    return block


def admission_config(manifest_path: str, instance: dict) -> dict:
    """声明的 config（准入与运行前核对共用）。"""
    block = _block(instance)
    manifest = _load_manifest(manifest_path)
    inst = {k: v for k, v in instance.items() if k not in ("admission", "force_group")}
    files: list = []
    spec = ((manifest.get("adapter") or {}).get("options") or {}).get("builder", "")
    mod = importlib.import_module(spec.partition(":")[0]) if ":" in spec else None
    if mod is not None and hasattr(mod, "admission_files"):
        files = sorted(os.path.abspath(p) for p in mod.admission_files(inst))
    return {"manifest": os.path.abspath(manifest_path),
            "instance": inst,
            "system_xml": os.path.abspath(block["system_xml"]),
            "evaluate_on": block.get("evaluate_on") or {"platform": "Reference", "properties": {}},
            "files": files}


def evaluator(config: dict):
    """HamiltonianIR force_provider 工厂（ADR-008 第 3 条）。"""
    import numpy as np
    import openmm as mm
    import openmm.unit as u

    from molink.forces import attach
    from molink.units import nm

    src = mm.XmlSerializer.deserialize(Path(config["system_xml"]).read_text())
    system = mm.System()  # 只有粒子与盒子：Context 的能量 = 模块的能量
    for i in range(src.getNumParticles()):
        system.addParticle(src.getParticleMass(i))
    system.setDefaultPeriodicBoxVectors(*src.getDefaultPeriodicBoxVectors())
    attach(system, _load_manifest(config["manifest"]), dict(config["instance"]), validate=True)
    ev = config.get("evaluate_on") or {}
    platform = mm.Platform.getPlatformByName(ev.get("platform", "Reference"))

    def context():
        return mm.Context(system, mm.VerletIntegrator(0.001), platform, dict(ev.get("properties") or {}))

    diagonal_only = False
    default = system.getDefaultPeriodicBoxVectors()
    if _reports_virial(system) and system.usesPeriodicBoundaryConditions() and not any(
            float(default[a][b].value_in_unit(u.nanometer)) for a in range(3) for b in range(3) if a != b):
        # 维里的非对角分量要倾斜盒子来差分,而 CUDA 平台上长方盒的 Context 不能中途变三斜:默认盒加 1e-6 nm 的倾斜,
        # 每次求值前 fn 照样设成调用方给的盒子。模块声明 "triclinic": false 时建不起来,退回长方盒,只查对角分量。
        a, b, c = [mm.Vec3(*v.value_in_unit(u.nanometer)) for v in default]
        system.setDefaultPeriodicBoxVectors(a, mm.Vec3(1e-6, b[1], 0), c)
        try:
            ctx = context()
        except Exception as e:  # noqa: BLE001
            if '"triclinic": false' not in str(e):
                raise
            system.setDefaultPeriodicBoxVectors(*default)
            ctx, diagonal_only = context(), True
    else:
        ctx = context()
    from molink.forces.loaded import loaded_identity
    _LAST_LOADED.clear()
    _LAST_LOADED.update(loaded_identity(ctx))
    kj, kjnm = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer

    def fn(positions, box):
        if box is not None:
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*map(float, v)) for v in nm(box)])
        ctx.setPositions(nm(positions) * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True)
        return (float(st.getPotentialEnergy().value_in_unit(kj)),
                np.asarray(st.getForces(asNumpy=True).value_in_unit(kjnm), dtype=np.float64))

    fn.context = ctx  # 调用方要关时用
    q = _quantities(system, ctx)
    if q is not None:
        fn.quantities = q  # 2026-12-22(ABI v1 §3.5):oracle 另查维里与每原子能量
        fn.diagonal_box_only = diagonal_only
    return fn


def _molink_forces(system) -> list:
    """System 里的 MOLINKForce;没有插件、或插件早于 ABI v1(没有 getReportVirial)时为空。"""
    try:
        import molinkforce
    except Exception:  # noqa: BLE001 - 不是 MOLINKForce 的模块
        return []
    M = molinkforce.MOLINKForce
    forces = [M.cast(f) for f in system.getForces() if M.isinstance(f)]
    return forces if all(hasattr(f, "getReportVirial") for f in forces) else []


def _reports_virial(system) -> bool:
    forces = _molink_forces(system)
    return bool(forces) and all(f.getReportVirial() for f in forces)


def _quantities(system, ctx):
    """实例要求模块写维里 / 每原子能量时(MOLINKForce.setReportVirial / setReportAtomEnergies),返回
    fn() -> {"virial": (3,3) 或 None, "atom_energies": (N,) 或 None}(最近一次力评估,全部 MOLINKForce 模块求和);否则 None。
    builder 加的其他力(例如只为建邻居表的零参数 NonbondedForce)不算在内;它们若有能量,oracle 的核对就不通过。"""
    import numpy as np
    forces = _molink_forces(system)
    if not forces:
        return None
    virial = all(f.getReportVirial() for f in forces)
    atoms = all(f.getReportAtomEnergies() for f in forces)
    if not (virial or atoms):
        return None

    def total(getter):
        return sum(np.asarray(getattr(f, getter)(ctx, m), float) for f in forces for m in range(f.getNumModules())
                   if f.getModuleProducesForces(m))

    return lambda: {"virial": total("getModuleVirial").reshape(3, 3) if virial else None,
                    "atom_energies": total("getModuleAtomEnergies") if atoms else None}


def load_declaration(manifest_path: str, instance: dict):
    """声明 JSON + 运行期 config -> ForceProviderDoc。"""
    plugins, _, _ = _hir()
    d = json.loads(Path(_block(instance)["declaration"]).read_text())
    d["config"] = admission_config(manifest_path, instance)
    return plugins.parse_declaration(d)


def _system(instance: dict, periodic: bool):
    _, PhysicalSystemDoc, import_openmm_system = _hir()
    b = _block(instance)
    doc, positions, _ = import_openmm_system(b["system_xml"], b["structure"], periodic=periodic or None)
    return PhysicalSystemDoc.model_validate(doc), positions


def _box(system_xml: str, periodic: bool):
    if not periodic:
        return None
    import numpy as np
    import openmm as mm
    import openmm.unit as u
    src = mm.XmlSerializer.deserialize(Path(system_xml).read_text())
    return np.array([v.value_in_unit(u.nanometer) for v in src.getDefaultPeriodicBoxVectors()], float)


def admit(manifest_path: str, instance: dict, *, register: bool = True):
    """跑准入（静态检查 + oracle）；通过且 register=True 时登记。返回 AdmissionReport。"""
    plugins, _, _ = _hir()
    decl = load_declaration(manifest_path, instance)
    system, positions = _system(instance, decl.periodic)
    report = plugins.admit_force_provider(decl, system, positions, box=_box(_block(instance)["system_xml"],
                                                                             decl.periodic),
                                          molink_manifest=_load_manifest(manifest_path))
    if _LAST_LOADED:  # 2026-12-16 (P1.4): what the oracle actually loaded (library, exports, device), recorded class
        report.measured["loaded"] = dict(_LAST_LOADED)
    if register and report.verdict == "admitted":
        plugins.register(_block(instance)["registry"], decl, system, report)
    return report


def check_force_admission(manifest: dict, manifest_path: str, instance: dict) -> dict:
    """运行前核对（ADR-008 第 5 条）。返回写进 run.json 的结果；拒跑抛 AdmissionRefused，配置错抛 ValueError。"""
    if not instance.get("admission"):
        return {"status": "not_admitted"}
    plugins, _, _ = _hir()
    decl = load_declaration(manifest_path, instance)
    builder = ((manifest.get("adapter") or {}).get("options") or {}).get("builder")
    if builder != decl.builder:
        raise AdmissionRefused("HI-PLG-007", f"manifest builder {builder!r} != admitted builder {decl.builder!r}")
    system, _ = _system(instance, decl.periodic)
    registry = _block(instance)["registry"]
    res = plugins.check(registry, decl.name, decl, system)
    if not res.ok:
        raise AdmissionRefused(res.code, res.message, res.diffs)
    return {"status": "admitted", "plugin": decl.name, "registry": os.path.abspath(registry),
            "admitted_at": (res.entry or {}).get("admitted_at"), "warnings": list(res.warnings),
            "loaded_at_admission": (((res.entry or {}).get("report") or {}).get("measured") or {}).get("loaded")}
