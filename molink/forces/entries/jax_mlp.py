"""JAX 导出的 MLP(molink.jaxmlp)作为 `openmm_force` force_provider 的 builder(docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 5)。

manifest:molink/forces/manifests/jax_mlp.yaml。返回 molink.jaxmlp.force.JaxForce 建的 MOLINKForce;按边模型且 System 里
没有 NonbondedForce 时,另返回一个零参数 NonbondedForce(只为让 OpenMM 建邻居表)。

实例配置(JSON / dict):
  model_dir     molink.jaxmlp.export 的输出目录(含 model.pjrt、meta.json;.pjrt 要在本卡架构上 jaxc 编过)(必填)
  periodic      是否周期(必填 true/false;与导出时一致。不从 System 推断,原因同 dpa4_deepmd)
  module        libmolink_jax_mlp.so 路径(不给取 MOLINK_JAX_MLP_LIB)
  pjrt_plugin   xla_cuda_plugin.so 路径(不给取 MOLINK_PJRT_PLUGIN)
  report_virial、report_atom_energies  可选 bool:另写维里 / 每原子能量(模型要用 export --quantities 导出;
                读法:MOLINKForce.getModuleVirial / getModuleAtomEnergies)
  derivatives   可选 [模型的全局参数名…]:MOLINKForce.addEnergyParameterDerivative(模型要用 export --quantities parameter_derivatives 导出)
  force_group   由 molink.forces.attach 处理
"""
from __future__ import annotations

from molink.jaxmlp.force import JaxForce, neighbor_source_status, read_meta, zero_nonbonded


_REPORT = (("report_virial", "virial"), ("report_atom_energies", "atom_energies"))


def check(instance: dict, system) -> dict:
    """核对实例与 System;返回 {"meta", "add_nonbonded"}。不建 Force、不碰 GPU。"""
    d = instance.get("model_dir")
    if not isinstance(d, str) or not d:
        raise ValueError("jax_mlp: instance 'model_dir' (molink.jaxmlp.export output directory) is required")
    meta = read_meta(d)
    n = system.getNumParticles()
    if int(meta["n_atoms"]) != n:
        raise ValueError(f"jax_mlp: model exported for {meta['n_atoms']} atoms, System has {n} (re-export)")
    periodic = instance.get("periodic")
    if not isinstance(periodic, bool):
        raise ValueError("jax_mlp: instance 'periodic' (true/false) is required")
    if bool(meta["periodic"]) != periodic:
        raise ValueError(f"jax_mlp: model exported as periodic={meta['periodic']}, instance says periodic={periodic}")
    for key, q in _REPORT:
        want = instance.get(key, False)
        if not isinstance(want, bool):
            raise ValueError(f"jax_mlp: {key} must be true or false; got {want!r}")
        if want and q not in meta.get("quantities", []):
            raise ValueError(f"jax_mlp: {key}: {d} was exported without {q} (molink.jaxmlp.export --quantities {q})")
    d = instance.get("derivatives", [])
    if not isinstance(d, list) or not set(map(str, d)) <= set(meta.get("globals", [])):
        raise ValueError(f"jax_mlp: derivatives must be a list of the model's globals {meta.get('globals', [])}; got {d!r}")
    if d and "parameter_derivatives" not in meta.get("quantities", []):
        raise ValueError(f"jax_mlp: derivatives: {instance['model_dir']} was exported without parameter_derivatives "
                         "(molink.jaxmlp.export --quantities parameter_derivatives)")
    add_nb = False
    if meta["form"] == "edges":
        add_nb = neighbor_source_status(system, float(meta["rcut_nm"]))
    return {"meta": meta, "add_nonbonded": add_nb}


def build(instance: dict, system):
    info = check(instance, system)
    meta = info["meta"]
    forces = []
    if info["add_nonbonded"]:
        forces.append(zero_nonbonded(system.getNumParticles(), float(meta["rcut_nm"]), bool(meta["periodic"])))
    f = JaxForce(instance["model_dir"], instance.get("module"), instance.get("pjrt_plugin"))
    f.setReportVirial(True) if instance.get("report_virial") else None
    f.setReportAtomEnergies(True) if instance.get("report_atom_energies") else None
    for name in instance.get("derivatives", []):
        f.addEnergyParameterDerivative(name)
    forces.append(f)
    return forces


def admission_files(instance: dict) -> list:
    """HamiltonianIR 准入（ADR-008）要跟踪的模型文件：登记记 {path, size}，变了要重新准入。
    jaxc.log 等日志不算；module / pjrt_plugin 路径已在实例里，登记自己会记。"""
    import os
    d = instance.get("model_dir") or ""
    names = ("model.pjrt", "meta.json", "model.mlir", "compile_options.pb", "cueq_plans.txt")
    return [os.path.join(d, x) for x in names if os.path.isfile(os.path.join(d, x))]
