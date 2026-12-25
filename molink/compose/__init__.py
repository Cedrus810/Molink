"""molink.compose:一份声明式组合配置 → 核对 → 自动决定共享与并发 → OpenMM Force(2026-12-22;
docs/DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md §3.1、§3.2,D5)。

配置(YAML / JSON / dict;不认识的键报错;相对路径以配置文件所在目录为准,dict 则以当前目录为准):
  molink_compose  1
  components      [{"id", "manifest", "instance"}…]:force_provider。manifest 是 molink/forces/manifests 里的名字或文件路径,
                  instance 同该 manifest 的实例(可带 force_group、admission)。manifest jax_mlp 的 instance 可以用 model_dirs
                  列出同一模型的几种导出(edges / shared_edges / shared_vec),供选择共享方式;同一 force_group 的模型合成一个
                  MOLINKForce。写了 admission 的模型只用登记过的 model_dir。
                  组件另有两个可选键(只用于 manifest jax_mlp;docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md):weight(数或
                  {"parameter", "default", "scale"})、observe_only(true:只在 MOLINKForce.observe 时评估,不参与动力学)
  execution       可选 {"platform": "CUDA", "precision": "mixed", "device": "0", "concurrency": "auto" | true | false,
                  "edge_sharing": "auto" | "none" | "edges" | "vectors", "async_execution": bool, "profiling": bool, "report_virial": bool,
                  "report_atom_energies": bool, "edge_builder": <.so>, "buffer_stats_library": <.so>,
                  "statistics": bool(同一 force_group 有两个以上模型时,统计它们的力分歧;molink.forces.hamiltonian.observe 读),
                  "cache_dir": <暖机结果目录>, "gpu_memory": {启动前的显存检查,molink.runtime.memory}};platform / precision / device 只用于暖机
  schedule        可选 {"report", "update", "save"}(molink.runtime.events):`molink run` 用;自己建 runner 时取 plan["schedule"]
  committee       可选,多模型集成(docs/DESIGN_2026-12-22_COMMITTEE.md),同一 force_group 要有两个以上 jax_mlp 组件:
                  {"every": 步数周期或步号表, "drive": "mean"(缺省:各模型权重 1/M,用平均力驱动)| "weights"(用各组件自己的 weight /
                  observe_only), "select": {"metric": "max" | "rms", "above": kJ/mol/nm}(可选,没有缺省阈值)}。
                  `molink run` 按 every 写 deviation.csv,并把超过阈值的构型存进 selected/
  states          可选,多个 Hamiltonian 的能量与参数导数(docs/DESIGN_2026-12-23_STATES.md):{"every": 步数周期或步号表,
                  "states": [{Context 参数: 值}…], "derivatives": [参数…] 或 {参数: 差分步长或 null}(可选)}。`molink run` 按 every 写 states.csv
  buffer_stats    可选,边长与边梯度的 GPU 统计(docs/DESIGN_2026-12-23_BUFFER_STATS.md):{"every": 步数周期或步号表, "items": [{"of":
                  "edge_lengths" | "edge_gradients", "component": id(edge_gradients 必写), "histogram": {"min", "max", "bins"}(可选),
                  "name"(可选)}]}。要共享边向量;`molink run` 按 every 取样,存恢复点时写 buffer_stats.json
  replace         可选,运行中按步号换模型(docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md):[{"at": 步号, "component": id, "model_dir" 或
                  "model_dirs": 新模型的导出目录}]。第 at 步的输出之后换,从下一步起用新模型;`molink run` 用,续跑时已换过的不能改
  mts             可选,多时间步(docs/DESIGN_2026-12-23_MTS.md):{"slow": [力组…], "every": n, "step_ps": 内步长, "temperature"、"friction"
                  (可选,一起给 = Langevin,都不给 = 恒能量)}。`molink run` 在补丁和组件都挂上之后建积分器,driver 不给 integrator;
                  schedule、states.every 等步号都按外步。自己建 Context 时用 molink.mts.integrator(system, **plan["mts"])
  system_patches  可选,先于组件改写 System 的补丁列表(molink.system_patch):attach() 和 `molink run` 执行;build() 不改 System,
                  调用方自己先跑 molink.system_patch.apply_patches
库路径缺省取环境变量:MOLINK_JAX_MLP_LIB、MOLINK_PJRT_PLUGIN、MOLINK_EDGE_BUILDER_LIB(没有时不共享边)、
MOLINK_BUFFER_STATS_LIB(写了 buffer_stats 时要有)。

用法:
  forces, plan = molink.compose.build(spec, system, positions=x, box=box)   # 不改 system
  plan = molink.compose.attach(spec, system, positions=x, box=box)          # 加进 system
  molink run --manifest molink/forces/manifests/compose.yaml --instance spec.yaml --driver …
"auto" 要暖机,暖机要坐标;没给坐标又没有缓存时,用不共享、不并发,并在计划里写明。
plan(dict,可 JSON 化)写明每个组件怎么建、共享 / 并发选了什么、各候选实测、没选的原因;plan_text(plan) 给人看。
observer 不在这里接(照旧用 molink.observer.reporter 或 `molink run` 的 observer 路径)。
"""
from __future__ import annotations

import copy
import json
import os

from molink.forces.entries.module_graph import parse_weight

from . import decide, graph

__all__ = ["load_spec", "build", "attach", "plan_text"]

_TOP = {"molink_compose", "components", "execution", "schedule", "system_patches", "committee", "states", "replace", "buffer_stats", "mts"}
_EXEC = {"platform", "precision", "device", "concurrency", "edge_sharing", "async_execution", "profiling", "report_virial", "report_atom_energies", "edge_builder", "cache_dir",
         "gpu_memory", "statistics", "buffer_stats_library"}
_COMP = {"id", "kind", "manifest", "instance", "weight", "observe_only"}
_ML = {"model_dir", "model_dirs", "periodic", "module", "pjrt_plugin", "force_group", "admission", "globals"}
_PATHS = ("model_dir", "module", "pjrt_plugin", "base_dir")
MANIFESTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "forces", "manifests")


def _keys(d, known, what):
    if not isinstance(d, dict):
        raise ValueError(f"compose: {what} must be a mapping; got {d!r}")
    bad = sorted(set(d) - known)
    if bad:
        raise ValueError(f"compose: {what}: unknown keys {bad} (known: {sorted(known)})")


def load_spec(spec, base_dir: str | None = None) -> dict:
    """配置 → 规范化的 dict(路径变绝对路径,补缺省值)。"""
    import yaml
    if isinstance(spec, (str, os.PathLike)):
        base_dir = base_dir or os.path.dirname(os.path.abspath(spec))
        with open(spec, encoding="utf-8") as fh:
            spec = yaml.safe_load(fh)
    base = base_dir or os.getcwd()
    absp = lambda p: p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))  # noqa: E731
    _keys(spec, _TOP, "spec")
    spec = copy.deepcopy(spec)
    if spec.get("molink_compose") != 1:
        raise ValueError(f"compose: molink_compose must be 1; got {spec.get('molink_compose')!r}")
    ex = spec.setdefault("execution", {}) or {}
    _keys(ex, _EXEC, "execution")
    ex = {"platform": "CUDA", "precision": "mixed", "concurrency": "auto", "edge_sharing": "auto", **ex}
    if ex["concurrency"] not in ("auto", True, False):
        raise ValueError(f"compose: execution.concurrency must be auto, true or false; got {ex['concurrency']!r}")
    if ex["edge_sharing"] not in ("auto",) + graph.SHARING:
        raise ValueError(f"compose: execution.edge_sharing must be auto, none, edges or vectors; got {ex['edge_sharing']!r}")
    for k in ("edge_builder", "buffer_stats_library", "cache_dir"):
        if ex.get(k):
            ex[k] = absp(ex[k])
    spec["execution"] = ex
    if ex.get("gpu_memory") is not None:
        from molink.runtime import memory
        ex["gpu_memory"] = memory.parse(ex["gpu_memory"])
    if spec.get("schedule") is not None:
        from molink.runtime.events import EventSchedule
        spec["schedule"] = EventSchedule(spec["schedule"]).spec()
    if spec.get("mts") is not None:
        from molink import mts
        spec["mts"] = mts.parse(spec["mts"])
    if spec.get("committee") is not None:
        c = spec["committee"]
        _keys(c, {"every", "drive", "select"}, "committee")
        from molink.forces.committee import parse_select
        from molink.runtime.events import ORDER_OBSERVE, EventSchedule
        if "every" not in c:
            raise ValueError("compose: committee needs 'every' (a period or a list of steps)")
        if c.get("drive", "mean") not in ("mean", "weights"):
            raise ValueError(f"compose: committee.drive must be mean or weights; got {c['drive']!r}")
        spec["committee"] = {"every": EventSchedule({"observe": c["every"]}, ORDER_OBSERVE).spec()["observe"], "drive": c.get("drive", "mean"),
                             "select": parse_select(c.get("select"), "compose: committee")}
        ex["statistics"] = True
    if spec.get("states") is not None:
        from molink.forces.states import parse_spec
        spec["states"] = parse_spec(spec["states"], "compose: states")
    comps = spec.get("components")
    if not isinstance(comps, list) or not comps:
        raise ValueError("compose: 'components' (a non-empty list) is required")
    seen = set()
    for c in comps:
        _keys(c, _COMP, "component")
        cid = c.get("id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"compose: every component needs its own id; got {cid!r}")
        seen.add(cid)
        if c.get("kind", "force_provider") != "force_provider":
            raise ValueError(f"compose: component {cid!r}: kind {c['kind']!r} is not composed here (force_provider only)")
        if not isinstance(c.get("manifest"), str):
            raise ValueError(f"compose: component {cid!r} needs a manifest (name or path)")
        named = os.path.join(MANIFESTS, c["manifest"] + ".yaml")
        c["manifest"] = named if os.path.isfile(named) else absp(c["manifest"])
        if not os.path.isfile(c["manifest"]):
            raise ValueError(f"compose: component {cid!r}: manifest {c['manifest']} not found")
        parse_weight(c.get("weight"), f"compose: component {cid!r}")
        if not isinstance(c.get("observe_only", False), bool):
            raise ValueError(f"compose: component {cid!r}: observe_only must be true or false; got {c['observe_only']!r}")
        if c.get("observe_only") and c.get("weight") is not None:
            raise ValueError(f"compose: component {cid!r}: an observe_only component has no weight")
        inst = c.setdefault("instance", {})
        if not isinstance(inst, dict):
            raise ValueError(f"compose: component {cid!r}: instance must be a mapping")
        for k in _PATHS:
            if isinstance(inst.get(k), str):
                inst[k] = absp(inst[k])
        if isinstance(inst.get("model_dirs"), list):
            inst["model_dirs"] = [absp(d) if isinstance(d, str) else d for d in inst["model_dirs"]]
    if spec.get("buffer_stats") is not None:
        from molink.forces.buffer_stats import parse_spec as parse_buffers
        spec["buffer_stats"] = parse_buffers(spec["buffer_stats"], comps, (spec.get("committee") or {}).get("every"))
    if spec.get("replace") is not None:
        from .replacing import parse
        spec["replace"] = parse(spec["replace"], comps, absp)
    return spec


def _stat(p):
    try:
        st = os.stat(p)
        return [os.path.abspath(p), st.st_size, int(st.st_mtime)]
    except OSError:
        return [p, None, None]


def _group_of(inst, cid):
    g = inst.get("force_group")
    if g is not None and not (isinstance(g, int) and not isinstance(g, bool) and 0 <= g <= 31):
        raise ValueError(f"compose: component {cid!r}: force_group {g!r} must be an integer in [0, 31]")
    return g or 0


def _decide(models, libs, ex, extra, system, positions, box, workdir, log, buffer_items=None) -> tuple:
    """一组模型(同一个 MOLINKForce)→ (module_graph 实例, 决策记录)。"""
    from molink.forces.entries import module_graph
    n, periodic = system.getNumParticles(), any(v["meta"]["periodic"] for m in models for v in m["variants"].values())
    rec = {"models": [m["id"] for m in models], "unavailable": {}}
    stats = "models" if ex.get("statistics") and len(models) > 1 else None
    reduction = {m["id"]: {k: m[k] for k in ("weight", "observe_only") if m.get(k) not in (None, False)} for m in models}
    reduction = {k: v for k, v in reduction.items() if v}
    if reduction:
        rec["reduction"] = reduction
    if stats:
        rec["statistics"] = {"name": stats, "terms": rec["models"]}
    want = [ex["edge_sharing"]] if ex["edge_sharing"] != "auto" else list(graph.SHARING)
    avail = []
    quantities = [q for q in ("virial", "atom_energies") if extra.get(f"report_{q}")]
    for s in want:
        used, why = graph.pick(models, s)
        lack = sorted({f"{m['id']} ({os.path.basename(v['dir'])}) {q}" for m, v in zip(models, used or [])
                       for q in quantities if q not in v["meta"].get("quantities", [])})
        if why is None and lack:
            why = "exported without " + ", ".join(lack) + " (molink.jaxmlp.export --quantities)"
        if used is not None and s != "none" and not libs.get("edge_builder"):
            why = "no edge_builder library (execution.edge_builder or MOLINK_EDGE_BUILDER_LIB)"
        if why is None and buffer_items and s != "vectors":
            why = "buffer_stats reads the shared edge vectors"
        if why is None and s != "none":
            bad = graph.contract_problems(graph.build(models, s, False, libs, statistics=stats, buffer_items=buffer_items), n, periodic)  # 建 Context 之前
            why = "; ".join(bad) or None
        if why is None:
            avail.append(s)
        else:
            rec["unavailable"][s] = why
    if not avail:
        raise ValueError(f"compose: no way to run {rec['models']}: " +
                         "; ".join(f"edge_sharing {k}: {v}" for k, v in rec["unavailable"].items()))
    conc = [ex["concurrency"]] if ex["concurrency"] != "auto" else [False, True]
    if len(models) < 2:  # 只有一条支路,开并发没有可并行的模块
        if ex["concurrency"] == "auto":
            conc = [False]
    options = [(s, c) for s in avail for c in conc]
    inst = lambda s, c: graph.build(models, s, c, libs, extra, stats, buffer_items)  # noqa: E731
    rec["options"] = [decide.key_name(*o) for o in options]
    if len(options) == 1:
        rec.update(sharing=options[0][0], concurrent=options[0][1], source="fixed", why="only one option")
        return inst(*options[0]), rec
    files = sorted({p for s in avail for v in graph.pick(models, s)[0] for p in (os.path.join(v["dir"], "model.pjrt"),
                                                                               os.path.join(v["dir"], "meta.json"))})
    dev = decide.device_identity()
    key = {"device": dev, "platform": ex["platform"], "precision": ex["precision"], "n_atoms": n, "options": rec["options"],
           "base_forces": sorted(system.getForce(i).getName() for i in range(system.getNumForces())), "extra": extra,
           "libraries": [_stat(libs[k]) for k in ("jax", "pjrt", "edge_builder") if libs.get(k)],
           "models": [_stat(p) for p in files], "groups": rec["models"]}
    if reduction:  # 只观测的模型平时不执行,耗时不同;没有时缓存键与以前相同
        key["reduction"] = reduction
    paths = ([os.path.join(workdir, "compose_decisions.json")] if workdir else []) + [decide.cache_path(dev, ex.get("cache_dir"))]
    for p in paths:  # 先看这次运行自己的记录(续跑不换执行方式),再看设备缓存
        d = decide.lookup(p, key)
        if d is not None:
            rec.update(d, source=f"cache {p}")
            break
    else:
        if positions is None:
            rec.update(sharing=avail[0], concurrent=conc[0], source="default",
                       why="no positions given and nothing cached: not measured")
            return inst(avail[0], conc[0]), rec
        props = {"Precision": ex["precision"]}
        if ex.get("device") is not None:
            props["DeviceIndex"] = str(ex["device"])

        def run(s, c):
            return decide.measure(system, lambda sys_: module_graph.build(inst(s, c), sys_), positions, box, ex["platform"], props)
        d = decide.choose(options, run, log)
        rec.update(d, source="measured")
        if not d["failed"]:
            decide.store(paths[-1], key, d)
    if workdir:
        os.makedirs(workdir, exist_ok=True)
        decide.store(paths[0], key, {k: rec[k] for k in ("sharing", "concurrent", "ms_per_step", "failed", "why")})
    return inst(rec["sharing"], rec["concurrent"]), rec


def build(spec, system, positions=None, box=None, workdir=None, log=print) -> tuple:
    """→ (Force 列表, plan)。不改 system。positions(nm,N×3)、box(nm,3×3):暖机用;workdir:运行的输出目录,决策另存一份在
    那里(compose_decisions.json),续跑时照用,不因缓存变化换执行方式。"""
    import openmm as mm

    from molink.forces import OpenMMForceAdapterError, resolve_builder
    from molink.forces.admission import check_force_admission
    from molink.forces.entries import module_graph
    from molink.jaxmlp.force import neighbor_source_status, zero_nonbonded
    from molink.manifest import load_manifest, validate_manifest
    spec = load_spec(spec)
    ex = spec["execution"]
    n = system.getNumParticles()
    plan = {"molink_compose": 1, "n_atoms": n, "execution": ex, "schedule": spec.get("schedule"), "components": [], "model_groups": [],
            "system": {"force_groups_in_use": sorted({system.getForce(i).getForceGroup() for i in range(system.getNumForces())})}}
    if spec.get("mts"):
        plan["mts"] = spec["mts"]
    if ex.get("gpu_memory") is not None:  # 建任何 Force / Context 之前;不够时按 on_shortage 提示或抛 MemoryError
        from molink.runtime import memory
        plan["gpu_memory"] = memory.check(ex["gpu_memory"], int(str(ex.get("device") or 0).split(",")[0]))
        log(("" if plan["gpu_memory"]["ok"] else "WARNING ") + plan["gpu_memory"]["message"])
    groups, others = {}, []
    for c in spec["components"]:  # 阶段 1:清单、准入、模型文件;全部在建 Force 之前
        m, inst = load_manifest(c["manifest"]), c["instance"]
        res = validate_manifest(m, subject=c["id"])
        if not res.ok:
            raise ValueError(f"compose: component {c['id']!r}: {res.summary()}")
        if m.get("kind") != "force_provider":
            raise ValueError(f"compose: component {c['id']!r}: manifest kind is {m.get('kind')!r}, only force_provider is composed")
        adm = check_force_admission(m, c["manifest"], inst)  # 没写 admission 块:not_admitted;拒绝时抛 AdmissionRefused
        g = _group_of(inst, c["id"])
        plan["components"].append({"id": c["id"], "manifest": m["name"], "force_group": g, "admission": adm["status"]})
        if m["name"] != "jax_mlp":
            if c.get("weight") is not None or c.get("observe_only"):
                raise ValueError(f"compose: component {c['id']!r}: weight and observe_only are only for manifest jax_mlp (use the "
                                 f"module keys of module_graph)")
            others.append((c, m, g))
            continue
        _keys(inst, _ML, f"component {c['id']!r} instance")
        if inst.get("admission") and inst.get("model_dirs"):
            raise ValueError(f"compose: component {c['id']!r}: an admitted model uses model_dir only (the admission covers one export)")
        groups.setdefault(g, []).append({"id": c["id"], "variants": graph.model_variants(c["id"], inst, system),
                                         "globals": inst.get("globals"), "inst": inst, "weight": c.get("weight"),
                                         "observe_only": c.get("observe_only", False)})
    if spec.get("committee"):
        big = {g: ms for g, ms in groups.items() if len(ms) > 1}
        if not big:
            raise ValueError("compose: committee needs two or more jax_mlp components in one force_group")
        for g, ms in big.items() if spec["committee"]["drive"] == "mean" else ():
            own = [m["id"] for m in ms if m["weight"] is not None or m["observe_only"]]
            if own:
                raise ValueError(f"compose: committee.drive mean sets the weights of force_group {g}, but {own} have weight or observe_only "
                                 f"of their own (use drive: weights)")
            for m in ms:
                m["weight"] = 1.0 / len(ms)
        plan["committee"] = {**spec["committee"], "groups": {str(g): [m["id"] for m in ms] for g, ms in big.items()}}
    for ms in groups.values():  # 只作用在一部分原子上的模型:写明区域里还留着哪些 MM 项(docs/DESIGN_2026-12-22_REGION_MODEL.md)
        for m in ms:
            r = next(iter(m["variants"].values()))["meta"].get("region")
            if r:
                from molink.jaxmlp.region import mm_terms_inside
                left = mm_terms_inside(system, r["atoms"])
                next(c for c in plan["components"] if c["id"] == m["id"])["region"] = {"n_atoms": len(r["atoms"]), "mm_terms_inside": left}
    overlaps = _region_overlaps([m for ms in groups.values() for m in ms])
    if overlaps:
        plan["region_overlaps"] = overlaps
    buffer_items = _buffer_groups(spec["buffer_stats"]["items"], groups) if spec.get("buffer_stats") else {}
    if spec.get("buffer_stats"):
        plan["buffer_stats"] = spec["buffer_stats"]
    forces, base = [], system  # base:后面的 builder 看到的 System(补过邻居表来源)
    rc = [float(v["meta"]["rcut_nm"]) for ms in groups.values() for m in ms for v in m["variants"].values() if v["meta"]["form"] != "positions"]
    if rc and neighbor_source_status(system, max(rc)):
        nb = zero_nonbonded(n, max(rc), any(v["meta"]["periodic"] for ms in groups.values() for m in ms for v in m["variants"].values()))
        forces.append(nb)
        base = mm.XmlSerializer.clone(system)
        base.addForce(mm.XmlSerializer.clone(nb))
        plan["system"]["added_nonbonded_cutoff_nm"] = max(rc)
    for g, models in sorted(groups.items()):  # 阶段 2、3:共享方式与并发
        libs = {}
        for k, key, env in (("jax", "module", "MOLINK_JAX_MLP_LIB"), ("pjrt", "pjrt_plugin", "MOLINK_PJRT_PLUGIN")):
            given = {m["inst"][key] for m in models if m["inst"].get(key)} or {os.environ.get(env)}
            if len(given) != 1 or not next(iter(given)):
                raise ValueError(f"compose: {[m['id'] for m in models]}: one {key} (instance or {env}) is needed; got {sorted(map(str, given))}")
            libs[k] = given.pop()
        libs["edge_builder"] = ex.get("edge_builder") or os.environ.get("MOLINK_EDGE_BUILDER_LIB")
        if buffer_items.get(g):
            libs["buffer_stats"] = ex.get("buffer_stats_library") or os.environ.get("MOLINK_BUFFER_STATS_LIB")
            if not libs["buffer_stats"]:
                raise ValueError("compose: buffer_stats needs its module library (execution.buffer_stats_library or MOLINK_BUFFER_STATS_LIB)")
        extra = {k: bool(ex[k]) for k in ("async_execution", "report_virial", "report_atom_energies") if ex.get(k) is not None}
        native = _native_derivatives(models, (spec.get("states") or {}).get("derivatives") or {})
        if native:  # 模型自己给 dE/dλ;没有时 states 按差分步长算
            extra["derivatives"] = native
        inst, rec = _decide(models, libs, ex, extra, base, positions, box, workdir, log, buffer_items.get(g))
        if ex.get("profiling"):  # 只开在最后真正用的那个 Force 上,不进暖机和缓存键
            inst["profiling"] = True
        plan["model_groups"].append({"force_group": g, **rec, "module_graph": copy.deepcopy(inst)})
        for f in module_graph.build(inst, base):
            f.setForceGroup(g)
            forces.append(f)
    for c, m, g in others:  # 其余组件:照各自 manifest 的 builder
        out = resolve_builder(m)(c["instance"], base)
        for f in out if isinstance(out, (list, tuple)) else [out]:
            if not isinstance(f, mm.Force):
                raise OpenMMForceAdapterError(f"compose: component {c['id']!r}: builder returned {type(f).__name__}, not an openmm.Force")
            f.setForceGroup(g)
            forces.append(f)
    return forces, plan


def _native_derivatives(models, wanted) -> list:
    """states 要的参数里,是这组模型的全局参数、且用到它的每个模型的每份导出都给 parameter_derivatives 的(插件要有 addEnergyParameterDerivative)。"""
    out = []
    for n in wanted:
        users = [v["meta"] for m in models if not m["observe_only"] for v in m["variants"].values() if n in (v["meta"].get("globals") or [])]
        if users and all("parameter_derivatives" in v.get("quantities", []) for v in users):
            out.append(n)
    if out:
        try:
            import molinkforce
        except ImportError:   # 没有插件:后面建 Force 时报错
            return out
        if not hasattr(molinkforce.MOLINKForce, "addEnergyParameterDerivative"):
            return []
    return out


def _buffer_groups(items, groups) -> dict:
    """{force_group: [统计项]}:写了 component 的跟着那个模型;没写的只在只有一组模型时才说得清。"""
    where, out = {m["id"]: g for g, ms in groups.items() for m in ms}, {}
    for it in items:
        if "component" not in it and len(groups) != 1:
            raise ValueError(f"compose: buffer_stats {it['name']!r}: name a component (the jax_mlp models are in {len(groups)} force groups)")
        out.setdefault(where[it["component"]] if "component" in it else next(iter(groups)), []).append(it)
    return out


def _region_overlaps(models) -> dict | None:
    """不同的区域共有的原子,以及这些原子上各模型权重之和(参数权重取初值)。只报告:容斥写对时和为 1(molink.jaxmlp.region.overlap_terms)。"""
    from collections import Counter

    from molink.forces.entries.module_graph import parse_weight
    acting = []
    for m in models:
        r = next(iter(m["variants"].values()))["meta"].get("region")
        if r and not m["observe_only"]:
            c, _name, default = parse_weight(m["weight"], "compose")
            acting.append((m["id"], frozenset(r["atoms"]), c * default))
    hit = Counter(i for a in {a for _id, a, _w in acting} for i in a)
    shared = {i for i, k in hit.items() if k > 1}
    if not shared:
        return None
    total = Counter(round(sum(w for _id, a, w in acting if i in a), 12) for i in shared)
    return {"models": [i for i, a, _w in acting if a & shared], "n_atoms": len(shared), "weights": [[w, k] for w, k in sorted(total.items())]}


def attach(spec, system, positions=None, box=None, workdir=None, log=print) -> dict:
    """build() 之后把 Force 加进 system;返回 plan(另有 force_indices)。"""
    from molink.system_patch import apply_patches
    spec = load_spec(spec)
    record = apply_patches(system, spec["system_patches"]) if spec.get("system_patches") else None
    forces, plan = build(spec, system, positions, box, workdir, log)
    if record is not None:
        plan["system_patch"] = record
    plan["force_indices"] = [system.addForce(f) for f in forces]
    return plan


def plan_text(plan: dict) -> str:
    out = [f"composition: {plan['n_atoms']} atoms, " + ", ".join(f"{c['id']} ({c['manifest']}, group {c['force_group']}, "
                                                               f"{c['admission']})" for c in plan["components"])]
    for c in plan["components"]:
        if c.get("region"):
            left = c["region"]["mm_terms_inside"]
            mm_ = [f"{v} {k}" for k, v in left["bonded"].items()] + ([f"{left['nonbonded_pairs']} nonbonded pairs"] if left["nonbonded_pairs"] else [])
            out.append(f"{c['id']} acts on {c['region']['n_atoms']} atoms; MM terms left inside them: {', '.join(mm_) or 'none'}"
                       + (" (counted on top of the model: right for a delta model, double counting for a replacement)" if mm_ else "")
                       + (f"; {left['constraints']} constraints" if left["constraints"] else ""))
    if plan.get("buffer_stats"):
        out.append(f"buffer statistics every {plan['buffer_stats']['every']}: " + ", ".join(i["name"] for i in plan["buffer_stats"]["items"]))
    if plan.get("region_overlaps"):
        o = plan["region_overlaps"]
        out.append(f"regions of {', '.join(o['models'])} overlap in {o['n_atoms']} atoms; total model weight there: "
                   + ", ".join(f"{w:g} on {k} atoms" for w, k in o["weights"]))
    for g in plan["model_groups"]:
        out.append(f"models {' + '.join(g['models'])}: edge sharing {g['sharing']}, concurrency {'on' if g['concurrent'] else 'off'} "
                   f"[{g['source']}] {g['why']}")
        for k, v in g.get("ms_per_step", {}).items():
            out.append(f"  {k}: " + " ".join(f"{x:.4f}" for x in v) + " ms/step")
        out += [f"  {k} not run: {v}" for k, v in {**g["unavailable"], **g.get("failed", {})}.items()]
    if plan.get("committee"):
        c = plan["committee"]
        out.append(f"committee {'; '.join(f'group {g}: ' + ', '.join(ms) for g, ms in c['groups'].items())}: driven by "
                   f"{'the mean force' if c['drive'] == 'mean' else 'the component weights'}, looked at every {c['every']}, "
                   + (f"frames kept when {c['select']['metric']} deviation > {c['select']['above']} kJ/mol/nm" if c["select"] else "no frames kept (no select)"))
    if plan.get("schedule"):
        out.append(f"schedule: {json.dumps(plan['schedule'])}")
    return "\n".join(out)
