"""JAX 模型组件 → module_graph 实例(共享方式 × 是否并发),以及不建 Context 的契约核对。

共享方式(模型要有对应形式的导出,molink.jaxmlp.export):
  none     每个模型自己筛边(form edges)
  edges    一个 edge_builder 筛边,模型读同一张边表(form shared_edges)
  vectors  另共享边向量,模型写 dE/dvec,由 edge_builder 的反向实例汇总成力(form shared_vec)
都是区域模型时,边表只含这些区域的原子(§13)。form positions 的模型不用边,三种方式里都原样放进去。不同 cutoff 的模型按最大的筛边(docs/MODULE_DATAFLOW_DESIGN.md §12)。
"""
from __future__ import annotations

import os
import sys

from molink.forces.entries.module_graph import parse_weight
from molink.jaxmlp.force import neighbor_atoms
from molink.jaxmlp.region import ranges

SHARING = ("none", "edges", "vectors")
_FORM = {"none": "edges", "edges": "shared_edges", "vectors": "shared_vec"}
# 同一个模型的几份导出必须一致的 meta 字段(只有执行形式与容量可以不同)
_SAME = ("model", "model_adapter", "model_config", "n_atoms", "periodic", "symbols", "globals", "globals_default", "rcut_nm",
         "matmul_precision", "region")


def model_variants(cid: str, inst: dict, system) -> dict:
    """{form: {"dir", "meta"}}。inst 给 model_dir 或 model_dirs(同一模型的几种导出)。"""
    from molink.forces.entries import jax_mlp
    dirs = inst.get("model_dirs", [inst["model_dir"]] if inst.get("model_dir") else None)
    if not isinstance(dirs, list) or not dirs or not all(isinstance(d, str) for d in dirs):
        raise ValueError(f"compose: component {cid!r} needs model_dir or model_dirs (a list of export directories)")
    out = {}
    for d in dirs:
        meta = jax_mlp.check({"model_dir": d, "periodic": inst.get("periodic")}, system)["meta"]
        if meta["form"] in out:
            raise ValueError(f"compose: component {cid!r}: two exports of form {meta['form']!r} ({out[meta['form']]['dir']}, {d})")
        for o in out.values():
            bad = [k for k in _SAME if o["meta"].get(k) != meta.get(k)]
            if bad:
                raise ValueError(f"compose: component {cid!r}: {o['dir']} and {d} are not the same model (they differ in {bad})")
        out[meta["form"]] = {"dir": os.path.abspath(d), "meta": meta}
    return out


def pick(models: list, sharing: str) -> tuple:
    """这种共享方式下每个模型用哪份导出:(列表, None) 或 (None, 原因)。"""
    out = []
    for m in models:
        v = m["variants"].get(_FORM[sharing]) or m["variants"].get("positions")
        if v is None:
            return None, f"{m['id']} has no export of form {_FORM[sharing]} (it has: {', '.join(sorted(m['variants']))})"
        out.append(v)
    if sharing != "none" and all(v["meta"]["form"] == "positions" for v in out):
        return None, "no model uses edges"
    return out, None


def build(models: list, sharing: str, concurrent: bool, libs: dict, extra: dict | None = None, statistics: str | None = None,
          buffer_items: list | None = None) -> dict:
    """module_graph 实例。libs: {"jax", "pjrt", "edge_builder"},有 buffer_items 时另要 "buffer_stats"。
    buffer_items:molink.forces.buffer_stats.parse_spec 的 items,各接一个只观测的统计模块(只能用共享边向量)。
    模型可带 "weight"、"observe_only"(module_graph 的同名键)。statistics:一组统计的名字,每个模型是一个 term
    (docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §4):共享边向量时每个模型另加一个只观测的反向实例,得到它自己的力。"""
    used, why = pick(models, sharing)
    if used is None:
        raise ValueError(f"compose: edge_sharing {sharing}: {why}")
    mods, bufs = [], []
    shared = [v for v in used if v["meta"]["form"] in ("shared_edges", "shared_vec")]
    if shared:
        rc = max(float(v["meta"]["rcut_nm"]) for v in shared)
        cap = max(int(v["meta"]["pair_capacity"]) for v in shared)
        regions = [v["meta"].get("region") for v in shared]
        atoms = sorted({i for r in regions for i in r["atoms"]}) if all(regions) else "all"
        outs = ["edges", "ecount"] + (["evec"] if sharing == "vectors" else [])
        cfg = {"rcut_nm": rc, "capacity": cap, "edges": "edges", "count": "ecount"}
        bufs += [{"name": "edges", "dtype": "int32", "count": 2 * cap}, {"name": "ecount", "dtype": "int32", "count": 2}]
        if sharing == "vectors":
            cfg["vectors"] = "evec"
            bufs.append({"name": "evec", "dtype": "float64", "count": 3 * cap})
        mods.append({"library": libs["edge_builder"], "config": cfg, "outputs": outs, "produces_forces": False,
                     "neighbor_lists": [{"name": "nl", "group_a": atoms, "d_max": rc}]})
    grads, terms = [], []  # grads: (缓冲名, 模型);terms: 每个模型的力由哪些模块给
    for m, v in zip(models, used):
        meta = v["meta"]
        mod = {"library": libs["jax"], "config": {"plugin": libs["pjrt"], "executable": os.path.join(v["dir"], "model.pjrt"),
                                                  "meta": os.path.join(v["dir"], "meta.json")}}
        if meta.get("globals"):
            mod["globals"] = {**dict(zip(meta["globals"], meta.get("globals_default", []))), **(m.get("globals") or {})}
        if meta["form"] == "edges":
            mod["neighbor_lists"] = [{"name": "nl", "group_a": neighbor_atoms(meta) if meta.get("region") else "all", "d_max": float(meta["rcut_nm"])}]
        elif meta["form"] in ("shared_edges", "shared_vec"):
            mod["inputs"] = ["edges", "ecount"]
            if meta["form"] == "shared_vec":
                g = f"gvec_{len(grads)}"
                grads.append((g, m, len(mods)))
                mod["inputs"].append("evec")
                mod["outputs"] = [g]
                bufs.append({"name": g, "dtype": "float64", "count": 3 * int(meta["pair_capacity"])})
        if m.get("weight") is not None and not m.get("observe_only"):
            mod["weight"] = m["weight"]
        if m.get("observe_only"):
            mod["observe_only"] = True
        terms.append([len(mods)])
        mods.append(mod)

    def backward(items):
        cfg = {"role": "backward", "capacity": cap, "edges": "edges", "count": "ecount", "grads": [g for g, _w in items]}
        mod = {"library": libs["edge_builder"], "inputs": ["edges", "ecount"] + cfg["grads"], "config": cfg}
        ws = [parse_weight(w, "compose") for _g, w in items]
        if any(w != (1.0, "", 1.0) for w in ws):  # 与模型模块的 weight 相同(插件按契约核对)
            mod["globals"] = {name: default for _w, name, default in ws if name}
            names = list(mod["globals"])
            cfg["grad_weights"] = [w for w, _n, _d in ws]
            cfg["grad_weight_globals"] = [names.index(n) if n else -1 for _w, n, _d in ws]
        return mod
    drive = [(g, m.get("weight")) for g, m, _k in grads if not m.get("observe_only")]
    if drive:
        mods.append(backward(drive))
    for g, m, k in grads:  # 只观测的模型总有自己的反向实例(读得到它的力)
        if statistics or m.get("observe_only"):
            next(t for t in terms if t == [k]).append(len(mods))
            mods.append({**backward([(g, None)]), "observe_only": True})
    if buffer_items:
        from molink.forces.buffer_stats import module as stats_module
        if sharing != "vectors" or not shared:
            raise ValueError("compose: buffer_stats reads the shared edge vectors (edge_sharing vectors)")
        written = {m["id"]: g for g, m, _k in grads}
        for it in buffer_items:
            buf = "evec" if it["of"] == "edge_lengths" else written.get(it["component"])
            if buf is None:
                raise ValueError(f"compose: buffer_stats {it['name']!r}: component {it['component']!r} has no edge gradients (its form is positions)")
            mods.append(stats_module(libs["buffer_stats"], buf, "float64", cap, 3, True, "ecount", "edges", it.get("histogram"), it["name"]))
    out = {"modules": mods, "concurrent_modules": bool(concurrent), **(extra or {})}
    if bufs:
        out["shared_buffers"] = bufs
    if statistics:
        out["statistics"] = [{"name": statistics, "terms": terms}]
    return out


# ---- 静态契约:与模块 create 之后自报的 molink_module_buffer_contract 逐键相同
#      (edge_builder.cu、jax_mlp_module.cpp;一致性由 experiments/2026-12-22_compose/d5 在 GPU 上核对)

def _edge_builder_contracts(cfg: dict, n_atoms: int, periodic: bool, atoms: str, names: list = ()) -> dict:
    cap, es = int(cfg["capacity"]), {"edge_set": cfg["edges"]}
    count = {"kind": "molink.edges.count/1", "capacity": cap, **es}
    if cfg.get("role") == "backward":
        out = {cfg["edges"]: {"kind": "molink.edges/1", "n_atoms": n_atoms, "capacity": cap, **es}, cfg["count"]: count}
        n = len(cfg["grads"])
        for g, w, i in zip(cfg["grads"], cfg.get("grad_weights", [1.0] * n), cfg.get("grad_weight_globals", [-1] * n)):
            out[g] = {"kind": "molink.edge_vectors.grad/1", "units": "kJ/mol/nm", "definition": "dE/d(x_j-x_i)",
                      "reduce": "once", "capacity": cap, **es, **({"reduce_weight": w} if w != 1.0 else {}),
                      **({"reduce_weight_parameter": names[i]} if i >= 0 else {})}
        return out
    out = {cfg["edges"]: {"kind": "molink.edges/1", "rcut_nm": float(cfg["rcut_nm"]), "periodic": periodic, "n_atoms": n_atoms,
                          "atoms": atoms, "direction": "unordered_ij", "order": "candidate", "superset_allowed": True,
                          "capacity": cap, **es}, cfg["count"]: count}
    if cfg.get("vectors"):
        out[cfg["vectors"]] = {"kind": "molink.edge_vectors/1", "units": "nm", "definition": "x_j-x_i", "pbc": "minimum_image",
                               "n_atoms": n_atoms, "capacity": cap, **es}
    return out


def _jax_contracts(meta: dict, inputs: list, outputs: list) -> dict:
    if meta["form"] not in ("shared_edges", "shared_vec"):
        return {}
    cap, n = int(meta["pair_capacity"]), int(meta["n_atoms"])
    es = {"edge_set": inputs[0]}
    e = {"kind": "molink.edges/1", "rcut_nm": float(meta["rcut_nm"]), "periodic": bool(meta["periodic"]), "n_atoms": n,
         "atoms": meta.get("region_atoms", "all"), "direction": "unordered_ij", "capacity": cap}
    if meta.get("region_atoms"):
        e["accepts_superset_atoms"] = True
    if meta.get("accepts_superset"):
        e["accepts_superset_rcut"] = True
    out = {inputs[0]: {**e, **es}, inputs[1]: {"kind": "molink.edges.count/1", "capacity": cap, **es}}
    if meta["form"] == "shared_vec":
        out[inputs[2]] = {"kind": "molink.edge_vectors/1", "units": "nm", "definition": "x_j-x_i", "pbc": "minimum_image",
                          "n_atoms": n, "capacity": cap, **es}
        out[outputs[0]] = {"kind": "molink.edge_vectors.grad/1", "units": "kJ/mol/nm", "definition": "dE/d(x_j-x_i)",
                           "reduce": "once", "capacity": cap, **es}
    return out


def describe(instance: dict, n_atoms: int, periodic: bool) -> list:
    """module_graph 实例 → HamiltonianIR check_buffer_contracts 的输入(只认 build() 放进去的三种模块)。"""
    from molink.jaxmlp.force import read_meta
    out = []
    for k, m in enumerate(instance["modules"]):
        cfg, ins, outs = m["config"], list(m.get("inputs", [])), list(m.get("outputs", []))
        if "executable" in cfg:
            d = os.path.dirname(cfg["meta"])
            name, con = f"module {k} (jax_mlp {os.path.basename(d)})", _jax_contracts(read_meta(d), ins, outs)
        elif "buffer" in cfg:
            name = f"module {k} (buffer_stats {cfg['name']})"
            con = {b: {"edge_set": cfg["edge_set"]} for b in ins} if cfg.get("edge_set") else {}
        else:
            nl = (m.get("neighbor_lists") or [{}])[0]
            a = nl.get("group_a", [])
            atoms = "group" if nl.get("group_b") else "all" if a == "all" or len(a) == n_atoms else ranges(a)
            name = f"module {k} (edge_builder{' backward' if cfg.get('role') == 'backward' else ''})"
            con = _edge_builder_contracts(cfg, n_atoms, periodic, atoms, list(m.get("globals") or {}))
        w, p, _d = parse_weight(m.get("weight"), name)
        out.append({"name": name, "inputs": ins, "outputs": outs, "contracts": con, "weight": w, "weight_parameter": p,
                    "observe_only": bool(m.get("observe_only"))})
    return out


def contract_problems(instance: dict, n_atoms: int, periodic: bool) -> list:
    """HamiltonianIR 静态比对的结果(每个冲突一句话);空 = 一致。不碰 GPU、不建 Context。"""
    try:
        import hamiltonianir  # noqa: F401
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "physics", "hamiltonianir", "src"))
    from hamiltonianir.plugins import check_buffer_contracts
    return [f.message for f in check_buffer_contracts(describe(instance, n_atoms, periodic))]
