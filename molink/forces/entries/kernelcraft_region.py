"""KERNELCRAFT 力区域作为 `openmm_force` force_provider 的 builder(2026-12-16;用户:"我们今天和明天主要工作是增加功能")。

12-09 留下的缺口:KERNELCRAFT 模块没有 molink.forces entry,用户要自己建 MOLINKForce、自己登记提交前检查
(experiments/2026-12-09_kc_host_boundary/RESULTS.md)。这里补上:实例里写 KERNELCRAFT 算子(cv_torsion_bias、
cv_table_bias、cv_rmsd_bias、cv_bias……,格式同 KERNELCRAFT step spec 的 operators),builder 从 System 建计划、
写计划文件、建 MOLINKForce,并登记设备守卫标志的提交前检查(molink.runtime.commit_checks)。

manifest:molink/forces/manifests/kernelcraft_region.yaml。实例配置(JSON / dict):
  operators     KERNELCRAFT 算子列表(必填;只写 name / type / params,inputs / outputs / kind 不写时按 force_provider 补)
  base_dir      算子里相对路径(ref_file、frames_file、coeff_file、indices_file、weights_file)的目录(缺省:当前目录)
                weights_file<sfx> 写 "@mass":从 System 取该轴组的质量,写成 base_dir 里的 .npy(com_distance / gyration)
  plan_file     计划文本写到哪(缺省 <base_dir>/kernelcraft_region.plan.txt)
  fuse          是否做融合(缺省 true;按合法性融合,不跑 cost model 标定)
  cse           2026-12-16(P2.1):true 时 cv_bias / cv_table_bias / cv_rmsd_bias 合成一次 cv_group 发射,同一 CV 只算一次(缺省关)
                "auto"(2026-12-22):按本机标定的 cost model 选(分不分组、二面角怎么划分)。标定按设备身份缓存
                (KERNELCRAFT_CALIB_DIR,缺省 build/kernelcraft-calib),没有缓存时现场测几秒;需要 KERNELCRAFT 库
                (KERNELCRAFT_LIB_DIR)。库或 GPU 用不了时退回 true 的做法,并在计划说明里写明原因
  memory        2026-12-16(P2.2):"arena" 时中间缓冲按存活区间打包进一块(缺省关)
  plan_cache    2026-12-16(P2.5):true 或缓存文件路径;键(算子、System 得来的 spec、选项、引用文件、编译器源码)逐字段比对,
                一致就不重新编计划(缺省关)
  globals_map   {"<算子名>.<参数>": "<全局参数名>"}:绑定 Context 全局参数(只有注册表里 bindable 的参数)
  globals       {全局参数名: 初值}(缺省用算子里写的值)
  tables        {表名: 初始系数 .npy}(缺省用计划里的初值);计划里的每张表都 addTable 成运行期表,
                之后 MOLINKForce.setTableValues(下标按表名字母序之外,见 table_indices)+ updateParametersInContext 改
  module        libkernelcraft_module.so 路径(缺省取环境变量 MOLINK_KC_MODULE)
  force_group   由 molink.forces.attach 处理
  async_execution  可选 bool:MOLINKForce.setAsyncExecution(MOLINK 链在独立 stream 上异步执行;2026-12-16)
  metad         本地 MetaD(一个 dict 或列表):往某张表上沉积山丘,见 kernelcraft_metad.py;builder 把方法登记到
                molink.runtime.local_methods,`molink run` 在段边界调用并随 checkpoint 存取(2026-12-16)
MOLINKForce 插件:PYTHONPATH 里能 import molinkforce,OPENMM_KOKKOS_PLUGIN_DIR 指向插件目录(同 molink.jaxmlp.force)。
KERNELCRAFT 包:import kernelcraft 不成功时把仓库的 compiler/ 加进 sys.path。
"""
from __future__ import annotations

import copy
import json
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _kernelcraft():
    try:
        import kernelcraft  # noqa: F401
    except ImportError:
        sys.path.insert(0, os.path.join(_REPO, "compiler"))
    from kernelcraft.runtime import force_region
    return force_region


def make_spec(instance: dict, system) -> dict:
    """实例 + System → KERNELCRAFT step spec(只用到 operators 与 system 的原子数、周期性、盒;质量与初态是 lower() 走通用的
    占位,不进力区域计划)。"""
    ops_in = instance.get("operators")
    if not isinstance(ops_in, list) or not ops_in:
        raise ValueError("kernelcraft_region: instance 'operators' (a non-empty list of KERNELCRAFT operators) is required")
    ops = []
    for o in ops_in:
        o = copy.deepcopy(o)
        if not isinstance(o, dict) or "name" not in o or "type" not in o or "params" not in o:
            raise ValueError(f"kernelcraft_region: each operator needs name, type, params; got {o!r}")
        o.setdefault("kind", "force_provider")
        o.setdefault("inputs", [{"buffer": "positions", "epoch": "t"}])
        o.setdefault("outputs", [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}])
        ops.append(o)
    n = system.getNumParticles()
    pbc = bool(system.usesPeriodicBoundaryConditions())
    a, b, c = system.getDefaultPeriodicBoxVectors()
    nm = lambda v: [float(v[0]._value), float(v[1]._value), float(v[2]._value)]  # noqa: E731
    box = [nm(a)[0], nm(b)[1], nm(c)[2]]
    return {"schema_version": "0", "run_identity": {"run_id": "molink-kernelcraft-region"},
            "system": {"n_particles": n, "pbc": pbc, "box": box, "topology": {"bonds": [], "exclusions": "1-2"},
                       "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
            "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                         "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
            "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
            "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes", "write_counts")},
                          "determinism_level": "run_to_run"},
            "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                           "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                           "compare_intermediates": True}}


def _mass_weights(spec, system, base_dir):
    """weights_file<sfx> 写 "@mass" 时(2026-12-16):按该轴的组(com_distance:atoms + atoms_b;gyration:atoms)从 System
    取质量,写 <base_dir>/<算子名>.<键>.mass.npy 并替换成这个文件名。"""
    import numpy as np
    for o in spec["operators"]:
        p = o["params"]
        for sfx in ("", "2", "3"):
            key = "weights_file" + sfx
            if p.get(key) != "@mass":
                continue
            ksfx = sfx if o["type"] == "cv_table_bias" else ""
            groups = [p.get("atoms" + ksfx)] + ([p.get("atoms_b" + ksfx)] if p.get("kind" + ksfx) == "com_distance" else [])
            idx = []
            for t in groups:
                if not isinstance(t, dict):
                    raise ValueError(f"kernelcraft_region: {o['name']}.{key} = @mass needs the atom groups of that axis")
                idx += list(t["indices"]) if "indices" in t else [int(v) for v in np.load(os.path.join(base_dir, t["indices_file"]))]
            m = np.asarray([system.getParticleMass(int(i)).value_in_unit_system(_md_units()) for i in idx], dtype=np.float64)
            fn = f"{o['name']}.{key}.mass.npy"
            np.save(os.path.join(base_dir, fn), m)
            p[key] = fn


def _md_units():
    import openmm.unit as u
    return u.md_unit_system


def _cost_consts():
    """本机的 cost model 常数:(consts, 说明)。库或 GPU 用不了时 (None, 原因)。"""
    from kernelcraft.analysis import calib_cache
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        consts, info = calib_cache.load_or_calibrate(bt.load())
        return consts, f"cost model constants {info['action']}: {info['path']}"
    except Exception as e:  # noqa: BLE001  标定只影响快慢,不影响结果
        return None, f"cost model not available ({type(e).__name__}: {e}); grouped by legality as with cse: true"


def _decision_lines(region, note):
    lines = [f"cse auto: {note}"]
    for d in region["explain"].get("cv_group_decisions", []):
        opts = ", ".join(f"{k} {v:.1f} us" for k, v in d.get("options_us", {}).items())
        lines.append(f"cse auto: {d['kind']} [{' '.join(d['members'])}] -> {d['chosen']}" + (f" ({opts})" if opts else ""))
    return lines


def export_region(instance: dict, system) -> tuple:
    """建计划并写计划文件;除了 cse "auto" 要读(或现场测)本机标定,不碰 GPU。返回 (region, plan_path, base_dir)。"""
    force_region = _kernelcraft()
    base_dir = instance.get("base_dir") or os.getcwd()
    spec = make_spec(instance, system)
    _mass_weights(spec, system, base_dir)
    from kernelcraft.frontends import validate as fv
    bad = [d for d in fv.validate_spec(spec, base_dir=base_dir, check_files=False) if d.code.startswith("KC-P") and d.severity == "error"]
    if bad:
        raise ValueError("kernelcraft_region: operators rejected: " + "; ".join(f"{d.code} {d.pointer}: {d.message}" for d in bad))
    kw = dict(fuse=bool(instance.get("fuse", True)), globals_map=instance.get("globals_map"))
    if instance.get("cse"):  # 2026-12-16(P2.1):通用 CSE,同一 CV 只算一次(缺省关,计划同之前)
        kw["cse"] = instance["cse"]
    note = None
    if instance.get("cse") == "auto":  # 2026-12-22(D4):真正按 cost model 选,以前没传常数、等同 true
        consts, note = _cost_consts()
        if consts is not None:
            kw["cost_consts"] = consts
    if instance.get("memory"):  # 2026-12-16(P2.2):中间缓冲打包进 arena(缺省关)
        kw["memory"] = instance["memory"]
    cache = instance.get("plan_cache")
    if cache:  # 2026-12-16(P2.5):计划缓存,键逐字段比对;true = <plan_file>.cache.json
        plan_path = instance.get("plan_file") or os.path.join(base_dir, "kernelcraft_region.plan.txt")
        cpath = plan_path + ".cache.json" if cache is True else cache
        region, _info = force_region.cached_export(spec, cpath, base_dir=base_dir, **kw)
    else:
        region = force_region.export(spec, base_dir=base_dir, **kw)
    if note is not None:
        region["explain_lines"] = _decision_lines(region, note) + list(region.get("explain_lines", []))
    plan = instance.get("plan_file") or os.path.join(base_dir, "kernelcraft_region.plan.txt")
    force_region.write_module_plan(region, plan)
    return region, plan, base_dir


def table_indices(region) -> dict:
    """{表名: MOLINKForce 表下标}:build 按计划里槽的顺序 addTable。"""
    return {name: k for k, (name, _t) in enumerate(sorted((region.get("tables") or {}).items(), key=lambda kv: kv[1]["slot"]))}


def build(instance: dict, system):
    import numpy as np
    region, plan, base_dir = export_region(instance, system)
    module = instance.get("module") or os.environ.get("MOLINK_KC_MODULE")
    if not module or not os.path.isfile(module):
        raise ValueError(f"kernelcraft_region: libkernelcraft_module.so not found ({module!r}); set instance 'module' "
                         "or MOLINK_KC_MODULE")
    from molink.jaxmlp.force import _load_plugins
    _load_plugins()
    import molinkforce
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(os.path.abspath(module))
    if instance.get("async_execution") is not None:  # 2026-12-16 (P1.2): MOLINKForce.setAsyncExecution, before the Context
        f.setAsyncExecution(bool(instance["async_execution"]))
    import uuid
    tag = f"kcr-{uuid.uuid4().hex[:12]}"  # 2026-12-16 (P1.1): this instance's own device-error check (commit_checks scope)
    f.setModuleConfig(json.dumps({"plan_file": os.path.abspath(plan), "tag": tag}))
    init = dict(instance.get("globals") or {})
    for k, g in enumerate(region["globals"]):
        f.addGlobalParameter(g, float(init.get(g, next(q["default"] for q in region["params"] if q["global"] == k))))
    for name, idx in table_indices(region).items():
        t = region["tables"][name]
        src = (instance.get("tables") or {}).get(name)
        vals = np.load(os.path.join(base_dir, src)) if src else np.asarray(region["slots"][t["slot"]]["data"])
        vals = np.ascontiguousarray(vals, dtype=np.float64).ravel()
        if vals.size != t["count"]:
            raise ValueError(f"kernelcraft_region: table {name!r} needs {t['count']} coefficients, got {vals.size}")
        k = f.addTable(name, [t["count"]])  # 2026-12-16:不放进 assert(PYTHONOPTIMIZE 下会被跳过,表就没建)
        if k != idx:
            raise RuntimeError(f"kernelcraft_region: addTable({name!r}) returned {k}, expected {idx}")
        f.setTableValues(idx, vals)
    _kernelcraft().register_commit_check(module, tag=tag)
    cfgs = instance.get("metad") or []
    if cfgs:
        from molink.runtime import local_methods
        from .kernelcraft_metad import TableMetaD
        idx = table_indices(region)
        for cfg in ([cfgs] if isinstance(cfgs, dict) else cfgs):
            name = cfg.get("table")
            if name not in idx:
                raise ValueError(f"kernelcraft_region metad: table {name!r} is not in the plan (tables: {sorted(idx)})")
            local_methods.register(TableMetaD(cfg, instance, base_dir, f, idx[name]))
    return [f]
