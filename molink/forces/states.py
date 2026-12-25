"""同一构型在多个 Hamiltonian(Context 参数取值不同)下的能量与参数导数(2026-12-23;docs/DESIGN_2026-12-23_STATES.md)。

  s = States(context, [{"lam": 0.0}, {"lam": 0.5}, {"lam": 1.0}], derivatives=["lam"])
  r = s.evaluate()                       # 当前坐标:{"energies": H 个(kJ/mol), "derivatives": {"lam": H 个 dU/dλ}}
  r = s.evaluate_frames(positions, boxes)  # T×N×3、T×3×3(数当作 nm,也收 Quantity):energies 是 T×H。按构型后处理用
  print(s.plan_text())                   # 每一部分怎么算、一个构型评估几次
  States(..., batch=32).evaluate_frames(positions, boxes)   # 单独在自己 force group 里的 jax_mlp 模型按 32 个一批算(molink.jaxmlp.batch),其余照旧
状态里没写的参数取 Context 的当前值。算完参数恢复原值,不改变轨迹(同 getState)。

少算的办法(结果与逐个状态整体评估相同),按 force group 分开看:
  不随这些参数变的力     所有状态合在一起只算一次
  只有 MOLINKForce 且 λ 是模块权重  一次评估得到各模块能量 E_m,U_k = Σ_m w_m(λ_k)·E_m
  其余(λ 在力的表达式里)   相同取值只算一次
MOLINKForce 与别的力在同一个 force group 时按"其余"算,结果一样,只是慢:给它单独的 force group。λ 是其中的模块权重时导数照样是解析的(2026-12-24)。
没有登记在 _NO_PARAMETERS 里、又查不到全局参数的力,当作随全部参数变(只会多算,不会算错)。

dU/dλ,λ 在 derivatives 里;不同的部分各自取第一种能用的办法,再相加:
  λ 只作模块权重          解析:Σ 常数因子·E_m
  λ 是模块自己的参数      MOLINKForce 登记了它(addEnergyParameterDerivative,模块另写 ∂E_m/∂λ)时:Σ w_m·∂E_m/∂λ,再加上一项
  力都登记了 addEnergyParameterDerivative(CustomCVForce / ATMForce 里面的力也要登记)   OpenMM 的导数
  其余                    中心差分 [U(λ+h) − U(λ−h)] / 2h,h 由调用方给:derivatives={"lam": h}。没有缺省值,没给就报错并点名是哪个力
"""
from __future__ import annotations

import csv
import json
import math
import os

from molink.forces import lifecycle
from molink.forces.lifecycle import identity
from molink.forces.quantities import _forces
from molink.rows import Rows
from molink.units import nm

# 能量不含 Context 参数的 OpenMM 力(恒压、恒温器的参数不进势能)
_NO_PARAMETERS = {"AndersenThermostat", "CMAPTorsionForce", "CMMotionRemover", "DrudeForce", "GBSAOBCForce", "GayBerneForce", "HarmonicAngleForce",
                  "HarmonicBondForce", "MonteCarloAnisotropicBarostat", "MonteCarloBarostat", "MonteCarloFlexibleBarostat",
                  "MonteCarloMembraneBarostat", "PeriodicTorsionForce", "RBTorsionForce", "RMSDForce"}


def _inner(f) -> list:
    """CustomCVForce / ATMForce 里面的力。"""
    if hasattr(f, "getCollectiveVariable"):
        return [f.getCollectiveVariable(i) for i in range(f.getNumCollectiveVariables())]
    if type(f).__name__ == "ATMForce":
        return [f.getForce(i) for i in range(f.getNumForces())]
    return []


def _parameters(f):
    """力的能量依赖的 Context 参数;None = 查不到(当作依赖全部)。"""
    out = set()
    if hasattr(f, "getNumGlobalParameters"):
        out = {f.getGlobalParameterName(i) for i in range(f.getNumGlobalParameters())}
    elif type(f).__name__ not in _NO_PARAMETERS:
        return None
    for g in _inner(f):
        p = _parameters(g)
        if p is None:
            return None
        out |= p
    return out


def _has_derivative(f, name) -> bool:
    p = _parameters(f)
    if p is not None and name not in p:
        return True
    n = f.getNumEnergyParameterDerivatives() if hasattr(f, "getNumEnergyParameterDerivatives") else 0
    return name in [f.getEnergyParameterDerivativeName(i) for i in range(n)] and all(_has_derivative(g, name) for g in _inner(f))


def _registered(f) -> set:
    """MOLINKForce 登记了的参数导数(2026-12-23 之前的构建没有)。"""
    return {f.getEnergyParameterDerivativeName(i) for i in range(f.getNumEnergyParameterDerivatives())} if hasattr(f, "addEnergyParameterDerivative") else set()


def _molink_parameters(f) -> tuple:
    """(进合力的模块自己的参数, 权重参数)。反向汇总模块绑的权重参数不改变能量,不算自己的。"""
    own, weight = set(), set()
    for m in range(f.getNumModules()):
        if hasattr(f, "getModuleObserveOnly") and f.getModuleObserveOnly(m):
            continue
        if hasattr(f, "getModuleWeightParameter") and f.getModuleWeightParameter(m):
            weight.add(f.getModuleWeightParameter(m))
        if "grad_weight_globals" not in f.getModuleConfig(m):
            own |= {f.getGlobalParameterName(i, m) for i in range(f.getNumGlobalParameters(m))}
    return own, weight


def _batch_models(f, context, batch: int, kind: str = "batch"):
    """MOLINKForce 里给能量的模块全是 jax_mlp 时:{模块: BatchModel}(kind = "hessian":HessianModel);有别的模块时 None。反向汇总模块与只观测的模块不给能量。"""
    out = {}
    for m in range(f.getNumModules()):
        if f.getModuleObserveOnly(m) or not f.getModuleProducesForces(m):
            continue
        cfg = json.loads(identity(f, context, m)["config"] or "{}")   # 这个 Context 在用的,不是 Force 上最后写的
        if cfg.get("role") == "backward":
            continue
        if "executable" not in cfg or "meta" not in cfg:
            return None
        if kind == "hessian":
            from molink.jaxmlp.hessian import HessianModel as Model
        else:
            from molink.jaxmlp.batch import BatchModel as Model
        out[m] = Model(os.path.dirname(cfg["meta"]), batch)
    return out


class _Part:
    """一次 getState 能一起算的一组力。depends:要重算它的参数;linear:只有 MOLINKForce,权重在 host 上合。"""

    def __init__(self, names, depends, linear, exact):
        self.names, self.depends, self.linear, self.exact, self.groups = list(names), sorted(depends), linear, exact, set()
        self.batch = None   # [每个 MOLINKForce 的 {模块: BatchModel}]
        self.batchable, self.running = False, None   # running:建 batch 时各模块实例的身份
        self.weighted = []   # 与别的力同组的 MOLINKForce:OpenMM 的导数里没有的权重参数,由模块能量补上


def _parse_states(states, what="states") -> list:
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    if not isinstance(states, (list, tuple)) or not states or not all(isinstance(s, dict) and all(isinstance(k, str) and num(v) for k, v in s.items()) for s in states):
        raise ValueError(f"{what}: must be a non-empty list of {{Context parameter: finite number}}; got {states!r}")
    return [{k: float(v) for k, v in s.items()} for s in states]


def _parse_derivatives(d, what="derivatives") -> dict:
    if d is None:
        return {}
    d = dict.fromkeys(d) if isinstance(d, (list, tuple)) and all(isinstance(n, str) for n in d) else d
    if not isinstance(d, dict) or not all(isinstance(k, str) and (h is None or isinstance(h, (int, float)) and not isinstance(h, bool) and 0 < h < math.inf)
                                          for k, h in d.items()):
        raise ValueError(f"{what}: must be a list of Context parameters, or {{parameter: difference step > 0 or null}}; got {d!r}")
    return {k: None if h is None else float(h) for k, h in d.items()}


class States:
    def __init__(self, context, states, derivatives=None, batch: int | None = None):
        self.context, self.states, self.steps = context, _parse_states(states), _parse_derivatives(derivatives)
        self.batch, self._frame, self._pre, self._terms = batch, None, {}, {}
        self.names = sorted({k for s in self.states for k in s} | set(self.steps))
        missing = [n for n in self.names if n not in dict(context.getParameters())]
        if missing:
            raise ValueError(f"states: the Context has no parameter {missing} (it has {sorted(dict(context.getParameters()))})")
        self.parts = self._split(context.getSystem())
        for p in self.parts:
            for n, h in self.steps.items():
                if h is None and n in p.depends and n not in p.exact:
                    raise ValueError(f"states: dU/d{n} of {p.names} (force groups {sorted(p.groups)}) is not available in closed form "
                                     f"(no addEnergyParameterDerivative on every force that uses it, or a module's own parameter); "
                                     f"give a difference step: derivatives={{{n!r}: h}}")
        self.evaluations = 0   # 上一个构型用了几次力评估

    def _split(self, system) -> list:
        every, groups, molink = set(self.names), {}, {}
        for f in _forces(system):
            molink.setdefault(f.getForceGroup(), []).append(f)
        for f in system.getForces():
            groups.setdefault(f.getForceGroup(), []).append(f)
            r = f.getReciprocalSpaceForceGroup() if hasattr(f, "getReciprocalSpaceForceGroup") else -1
            if r >= 0 and r != f.getForceGroup():   # 倒空间在另一个 force group:那一组也有它的能量
                groups.setdefault(r, []).append(f)
        linear, merged = [], {}
        for g, fs in sorted(groups.items()):
            mk = molink.get(g, [])
            deps = [_molink_parameters(f) for f in mk]
            models = [_batch_models(f, self.context, self.batch) for f in mk] if self.batch and mk and len(mk) == len(fs) else [None]
            if mk and len(mk) == len(fs) and (any(w & every for _o, w in deps) or None not in models):
                own = set().union(*[o for o, _w in deps]) & every
                exact = {n for n in own & set(self.steps) if all(n in _registered(f) for f, (o, _w) in zip(mk, deps) if n in o)}
                p = _Part([f.getName() for f in mk], own, mk, exact)
                p.groups.add(g)
                p.batch, p.batchable = (None if None in models else models), bool(self.batch)
                p.running = self._running(mk) if self.batch else None
                linear.append(p)
                continue
            others = [f for f in fs if not self._is_molink(f)]
            dep, exact = set().union(*[o | w for o, w in deps]) & every, set(self.steps)
            exact -= {n for f, (o, _w) in zip(mk, deps) for n in o if n not in _registered(f)}
            for f in others:
                q = _parameters(f)
                dep |= every if q is None else q & every
                exact = {n for n in exact if _has_derivative(f, n)}
            key = (frozenset(dep), frozenset(exact & dep))
            p = merged.setdefault(key, _Part([], dep, None, exact & dep))
            p.names += [f.getName() for f in fs]
            p.groups.add(g)
            p.weighted += [(f, (w & p.exact) - _registered(f)) for f, (_o, w) in zip(mk, deps) if (w & p.exact) - _registered(f)]
        return list(merged.values()) + linear

    @staticmethod
    def _is_molink(f) -> bool:
        try:
            import molinkforce
        except ImportError:
            return False
        return molinkforce.MOLINKForce.isinstance(f)

    # ---- 一个构型 ----
    def _set(self, values: dict) -> None:
        for n, v in values.items():
            if self._now[n] != v:
                self.context.setParameter(n, v)
                self._now[n] = v

    def _raw(self, i: int, full: dict):
        """第 i 部分在 full 取值下的评估(同样的取值只算一次):(能量, 导数, 同组 MOLINKForce 的模块能量) 或各 MOLINKForce 的 (模块能量, {(模块, 参数): ∂E_m/∂g})。"""
        import openmm.unit as u
        p = self.parts[i]
        key = (i,) + tuple(full[n] for n in p.depends)
        if key in self._pre and key not in self._cache:
            self._cache[key] = self._pre[key](self._frame[0])
        if key not in self._cache:
            if self._frame is not None:
                self._frame[1]()
            self._set({n: full[n] for n in p.depends})
            st = self.context.getState(getEnergy=True, getParameterDerivatives=bool(p.exact) and not p.linear, groups=p.groups)
            self.evaluations += 1
            self._cache[key] = ([(list(f.getModuleEnergies(self.context)), self._module_derivatives(f) if p.exact else {}) for f in p.linear] if p.linear else
                                (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), dict(st.getEnergyParameterDerivatives()) if p.exact else {},
                                 [list(f.getModuleEnergies(self.context)) for f, _n in p.weighted]))
        return self._cache[key]

    def _module_derivatives(self, f) -> dict:
        out = {}
        for m in range(f.getNumModules()):
            if f.needsParameterDerivatives(m):
                for k, d in enumerate(f.getModuleParameterDerivatives(self.context, m)):
                    out[m, f.getGlobalParameterName(k, m)] = d
        return out

    def _combine(self, i: int, full: dict, only: str | None = None) -> float:
        """线性部分:Σ w_m·E_m;only 给出时是对它的导数:以它为权重参数的模块取常数因子·E_m,自己的全局参数里有它的模块再加 w_m·∂E_m/∂g。"""
        terms = (i, only) + tuple(full.values())
        if terms not in self._terms:   # 权重不随构型变:一次 evaluate / evaluate_frames 里只查一遍
            self._terms[terms] = [self._weights(f, full, only) for f in self.parts[i].linear]
        total = 0.0
        for (w, c), (e, d) in zip(self._terms[terms], self._raw(i, full)):
            total += sum([k * e[m] for m, k in (w if only is None else c).items()])
            if only is not None:
                total += sum([w[m] * v for (m, n), v in d.items() if n == only and m in w])
        return total

    def _weights(self, f, full: dict, only) -> tuple:
        """({模块: 权重}, {模块: 权重对参数 only 的常数因子}),都只列不为 0 的(权重为 0 的模块能量可以是 inf / NaN)。"""
        w, c = {}, {}
        for m in range(f.getNumModules()):
            if f.getModuleObserveOnly(m) or not f.getModuleProducesForces(m):
                continue
            q, k = f.getModuleWeightParameter(m), f.getModuleWeight(m)
            w[m] = k * (1.0 if not q else full[q] if q in full else self.context.getParameter(q))
            c[m] = k if q and q == only else 0.0
        return {m: v for m, v in w.items() if v != 0}, {m: v for m, v in c.items() if v != 0}

    def _energy(self, i: int, full: dict) -> float:
        return self._combine(i, full) if self.parts[i].linear else self._raw(i, full)[0]

    def _derivative(self, i: int, full: dict, name: str) -> float:
        p = self.parts[i]
        if name in p.depends and name not in p.exact:
            h = self.steps[name]
            hi, lo = full[name] + h, full[name] - h
            return (self._energy(i, {**full, name: hi}) - self._energy(i, {**full, name: lo})) / (hi - lo)
        if p.linear:
            return self._combine(i, full, name)
        if name not in p.exact:
            return 0.0
        _e, d, modules = self._raw(i, full)
        return float(d.get(name, 0.0)) + sum(k * e[m] for (f, names), e in zip(p.weighted, modules) if name in names
                                             for m, k in self._weights(f, full, name)[1].items())

    def _points(self, p, start) -> list:
        """第 p 部分一个构型要评估的参数取值(按 p.depends 的顺序),含差分的两侧。"""
        pts = dict.fromkeys(tuple({**start, **s}[n] for n in p.depends) for s in self.states)
        for n in [n for n, h in self.steps.items() if n in p.depends and n not in p.exact]:
            j = p.depends.index(n)
            pts.update(dict.fromkeys(q[:j] + (q[j] + d,) + q[j + 1:] for q in [tuple({**start, **s}[k] for k in p.depends) for s in self.states]
                                     for d in (self.steps[n], -self.steps[n])))
        return list(pts)

    def _running(self, forces) -> list:
        return [identity(f, self.context, m) for f in forces for m in range(f.getNumModules())]

    def _refresh(self) -> None:
        """模块换过(replaceModule)就按现在的重建:同一个目录重新导出后替换时 config 不变,所以连第几个实例一起比。"""
        for p in self.parts:
            if p.batchable and p.running != self._running(p.linear):
                models = [_batch_models(f, self.context, self.batch) for f in p.linear]
                p.batch, p.running = (None if None in models else models), self._running(p.linear)

    def _batched(self, positions, boxes) -> dict:
        """能按批算的部分先一次算好:{_raw 的键: 第几帧 → 与 _raw 相同的返回值}。"""
        start, pre = {n: self.context.getParameter(n) for n in self.names}, {}
        for i, p in enumerate(self.parts):
            if p.batch is None:
                continue
            pts, done = self._points(p, start), []
            for f, models in zip(p.linear, p.batch):
                done.append({})
                for m, b in models.items():
                    names = [f.getGlobalParameterName(k, m) for k in range(f.getNumGlobalParameters(m))]
                    val = [dict(zip(p.depends, q)) for q in pts]
                    g = [[v[n] if n in v else self.context.getParameter(n) for n in names] for v in val]
                    d = bool(p.exact) and f.needsParameterDerivatives(m)
                    done[-1][m] = names, d, b.evaluate(positions, boxes, states=g, want=("energy",) + (("parameter_derivatives",) if d else ()))
            for s, q in enumerate(pts):
                def at(t, s=s, done=done, forces=p.linear):
                    return [([float(r[m][2]["energy"][t, s]) if m in r else 0.0 for m in range(f.getNumModules())],
                             {(m, n): float(o["parameter_derivatives"][t, s, k]) for m, (names, d, o) in r.items() if d for k, n in enumerate(names)})
                            for f, r in zip(forces, done)]
                pre[(i,) + q] = at
        return pre

    def evaluate(self) -> dict:
        import numpy as np
        start = {n: self.context.getParameter(n) for n in self.names}
        self._now, self._cache, self.evaluations = dict(start), {}, 0
        if self._frame is None:
            self._terms = {}
        fulls = [{**start, **s} for s in self.states]
        parts = range(len(self.parts))
        kept = lifecycle.save(self.context) if self._frame is None else b""   # 有内部状态的模块:求值不算进它的历史
        try:
            U = np.array([sum(self._energy(i, f) for i in parts) for f in fulls])
            D = {n: np.array([sum(self._derivative(i, f, n) for i in parts) for f in fulls]) for n in self.steps}
        finally:
            self._set(start)
            self._cache = {}
            if kept:
                lifecycle.load(self.context, kept)
        return {"energies": U, "derivatives": D}

    def evaluate_frames(self, positions, boxes=None) -> dict:
        """逐构型评估。结束后恢复 Context 原来的坐标与盒子;跑着的动力学里请用 evaluate()。"""
        import numpy as np
        import openmm as mm
        try:
            old = self.context.getState(getPositions=True)
        except mm.OpenMMException:   # 还没设过坐标
            old = None
        rows, self._terms, boxes = [], {}, nm(boxes)
        self._refresh()
        kept = lifecycle.save(self.context)
        try:
            if any(p.batch for p in self.parts):
                positions = nm(positions if hasattr(positions, "value_in_unit") else list(positions))
                self._pre = self._batched(positions, boxes if boxes is not None else
                                          nm((old or self.context.getState()).getPeriodicBoxVectors(asNumpy=True)))
            for k, x in enumerate(positions):
                placed = []

                def place():   # 全部部分都按批算好时不用动 Context
                    if not placed:
                        placed.append(1)
                        if boxes is not None:
                            self.context.setPeriodicBoxVectors(*[mm.Vec3(*map(float, v)) for v in boxes[k]])
                        self.context.setPositions(nm(x))
                self._frame = k, place
                rows.append(self.evaluate())
        finally:
            self._frame, self._pre, self._terms = None, {}, {}
            if kept:
                lifecycle.load(self.context, kept)
            if old is not None:
                self.context.setPeriodicBoxVectors(*old.getPeriodicBoxVectors())
                self.context.setPositions(old.getPositions(asNumpy=True))
        return {"energies": np.array([r["energies"] for r in rows]), "derivatives": {n: np.array([r["derivatives"][n] for r in rows]) for n in self.steps}}

    def plan(self) -> list:
        self._refresh()
        start = {n: self.context.getParameter(n) for n in self.names}
        out = []
        for p in self.parts:
            pts = self._points(p, start)
            how = {n: "weight" if p.linear and n not in p.depends else "force" if n in p.exact else "difference" for n in self.steps
                   if n in p.depends or p.linear and any(n in _molink_parameters(f)[1] for f in p.linear)}
            out.append({"forces": p.names, "force_groups": sorted(p.groups), "depends_on": p.depends, "linear_in_weights": bool(p.linear),
                        "evaluations": len(pts), "derivatives": how, **({"batch": self.batch} if p.batch else {})})
        return out

    def plan_text(self) -> str:
        rows = self.plan()
        n = sum(r["evaluations"] for r in rows)
        out = [f"{len(self.states)} states, parameters {self.names}: {n} evaluations per frame"]
        for r in rows:
            out.append(f"  groups {r['force_groups']} {', '.join(r['forces'])}: {r['evaluations']} x"
                       + (f", re-evaluated for {r['depends_on']}" if r["depends_on"] else ", the same in every state" if not r["linear_in_weights"] else "")
                       + (", module weights combined afterwards" if r["linear_in_weights"] else "")
                       + (f", frames in batches of {r['batch']}" if "batch" in r else "")
                       + "".join(f"; d/d{k}: {v}" for k, v in r["derivatives"].items()))
        return "\n".join(out)


def parse_spec(spec, what="states") -> dict:
    """`molink run` 组合配置的 states 键 → 规范化的 dict。"""
    from molink.runtime.events import ORDER_OBSERVE, EventSchedule
    if not isinstance(spec, dict) or not {"every", "states"} <= set(spec) <= {"every", "states", "derivatives"}:
        raise ValueError(f"{what}: needs every and states, optionally derivatives; got {spec!r}")
    return {"every": EventSchedule({"states": spec["every"]}, ORDER_OBSERVE).spec()["states"], "states": _parse_states(spec["states"], f"{what}.states"),
            "derivatives": _parse_derivatives(spec.get("derivatives"), f"{what}.derivatives")}


class Writer:
    """states.csv:每次一行,step、各状态的势能 U_<k>、各导数 dU_d<λ>_<k>(kJ/mol);k 是状态的下标。`molink run` 用。
    续跑沿用文件里已有的列顺序(run 的身份比对不看 derivatives 的键顺序)。"""

    def __init__(self, context, outdir: str, states, derivatives=None, scopes=()):
        self.states, self.scopes, self.csv = States(context, states, derivatives), scopes, os.path.join(outdir, "states.csv")
        self.rows = Rows(self.csv)
        self.order = list(self.states.steps)

    def _header(self, order) -> list:
        H = range(len(self.states.states))
        return ["step"] + [f"U_{k}" for k in H] + [f"dU_d{n}_{k}" for n in order for k in H]

    def check_header(self) -> None:
        """续跑之前:导数的列顺序照文件里的;列与现在要写的不同时抛 ValueError,不碰文件。没有文件或文件是空的:新开一个。"""
        if not os.path.isfile(self.csv):
            return
        with open(self.csv, newline="") as fh:
            old = next(csv.reader(fh), None)
        if not old:
            return
        order = sorted(self.order, key=lambda n: old.index(f"dU_d{n}_0") if f"dU_d{n}_0" in old else len(old))
        if self._header(order) != old:
            raise ValueError(f"{self.csv} has the columns {old}; this run writes {self._header(order)}")
        self.order = order

    def start(self, step: int) -> None:
        """step = 0 新开跑;> 0 续跑,裁掉这一步之后的行。"""
        self.rows.close()
        if step > 0:
            self.check_header()
        rows = open(self.csv).read().splitlines()[1:] if step > 0 and os.path.isfile(self.csv) else []
        with open(self.csv, "w", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerow(self._header(self.order))
            fh.write("".join(r + "\n" for r in rows if r and int(r.split(",")[0]) <= step))

    def write(self, step: int) -> None:
        from molink.runtime import commit_checks
        r = self.states.evaluate()
        commit_checks.run(self.scopes)
        self.rows.write(",".join([str(step)] + [repr(float(v)) for a in [r["energies"], *[r["derivatives"][n] for n in self.order]] for v in a]) + "\n")
