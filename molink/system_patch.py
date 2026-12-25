"""声明式改写 openmm.System(2026-12-22,F4;docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.1)。

record = apply_patches(system, patches)   # 先在副本上整个跑一遍,全部通过才改 system;任何一步不行就抛 SystemPatchError,system 不变
patches 是列表,按顺序执行;每条 {"op": …, 参数}(不认识的键报错):

mask_region_bonded         区域内的键项置零(参数改成 0,项的编号不变)
    atoms        原子下标列表
    mode         "internal"(缺省;全部原子都在区域里的项)| "touching"(至少一个原子在区域里)
    force_types  缺省 ["HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "RBTorsionForce", "CMAPTorsionForce"]
    ignore       明知有、但不处理的力类型。System 里别的键类力在区域里有项、又没写在这里时报错,不静默跳过
add_nonbonded_exclusions   区域内部原子对不算非键:NonbondedForce 加全零 exception,CustomNonbondedForce 加 exclusion
    atoms
    on_conflict  "error"(缺省;已有不为零的 exception,如 1-4 对,就报错)| "zero"(改成零,记进结果)
    ignore       不处理的非键类力(GBSAOBCForce、CustomGBForce……)。同上,不静默跳过
switch_region_mm           区域内部的 MM 乘 (1 − λ),λ 是 Context 参数(MM → ML/MM 的自由能,docs/DESIGN_2026-12-23_FREE_ENERGY.md)
    atoms
    parameter    λ 的名字;模型的权重绑同一个名字
    default      λ 的初值,缺省 0
    force_group  加回来的力的力组;缺省取编号最大的空组(和 PME 同组时,多状态求值每个 λ 都要重算 PME)
    等于前两条补丁(on_conflict: zero),再用几个自定义力把摘掉的键项和区域内的库仑 + LJ 乘 (1 − λ) 加回来。NonbondedForce 不随 λ 变。
    只认 NoCutoff / Ewald / PME;区域里有 CMAP、自定义键力,或 System 有 CustomNonbondedForce 时报错
subtract_region_mm         另加一份负的区域内 MM,原来的力场不动(多时间步,docs/DESIGN_2026-12-23_MTS.md)
    atoms
    force_group  必写,与模型同一个力组:这一组合起来是"模型 − 区域内 MM",变化慢,可以隔几步算一次;其余力组是完整的 MM
    parameter    可选:λ 的名字,减去的是 λ × 区域内 MM;模型的权重绑同一个名字,总势就与 switch_region_mm 的写法相同(2026-12-24)
    default      λ 的初值,缺省 0;只在写了 parameter 时能给
    总力与"摘掉区域内 MM 再加模型"相同,所以不要再写 mask_region_bonded / add_nonbonded_exclusions。限制同 switch_region_mm
replace_force              摘掉一个力,换成一个 force_provider 模块
    target_type  OpenMM 力的类名,在 System 里必须唯一(不唯一时用 target_index 指明)
    replacement  {"manifest": 清单名或路径, "instance": {…}};builder 看到的是还没摘掉原力的 System(可以读电荷等参数)
    preserve_group  缺省 true:新力用原来的力组;false:用 instance 的 force_group
    清单要写 physics.displaces 列出它替换的类名(HamiltonianIR check_replacement);有 admission 块的先做准入核对
assign_force_groups        {"mapping": {力的下标(字符串)或唯一的类名 / getName(): 力组}}
    前面的 replace_force 换进来的力只能按下标指(排在最后),它的力组通常直接用 preserve_group 或 instance.force_group 定。
    结果里两个力同组、而且其中一个是这里指定的,就报错;确实要同组时写 "allow_shared": true

record(可 JSON 化)写明每条补丁改了什么;`molink run` 的组合配置(molink.compose)里写 system_patches 时,record 存成
<out>/system_patch.json,并进续跑身份。约束(constraints)不动,区域里的约束数记在结果里。
"""
from __future__ import annotations

import copy
import json

FORMAT = 1
_BONDED = ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "RBTorsionForce", "CMAPTorsionForce")
# (项数, 读, 写, 参数里哪一段是原子)
_TERMS = {"HarmonicBondForce": ("getNumBonds", "getBondParameters", "setBondParameters", slice(0, 2)),
          "HarmonicAngleForce": ("getNumAngles", "getAngleParameters", "setAngleParameters", slice(0, 3)),
          "PeriodicTorsionForce": ("getNumTorsions", "getTorsionParameters", "setTorsionParameters", slice(0, 4)),
          "RBTorsionForce": ("getNumTorsions", "getTorsionParameters", "setTorsionParameters", slice(0, 4)),
          "CMAPTorsionForce": ("getNumTorsions", "getTorsionParameters", "setTorsionParameters", slice(1, 9))}
# 其余会给一组固定原子加能量的力:(项数, 第 k 项的原子)
_OTHER_BONDED = {
    "CustomBondForce": ("getNumBonds", lambda f, k: f.getBondParameters(k)[:2]),
    "CustomAngleForce": ("getNumAngles", lambda f, k: f.getAngleParameters(k)[:3]),
    "CustomTorsionForce": ("getNumTorsions", lambda f, k: f.getTorsionParameters(k)[:4]),
    "CustomCompoundBondForce": ("getNumBonds", lambda f, k: f.getBondParameters(k)[0]),
}
_OTHER_NONBONDED = ("GBSAOBCForce", "CustomGBForce", "GayBerneForce", "CustomHbondForce", "CustomManyParticleForce", "AmoebaMultipoleForce",
                    "AmoebaVdwForce", "AmoebaGeneralizedKirkwoodForce", "AmoebaWcaDispersionForce", "HippoNonbondedForce",
                    "ConstantPotentialForce", "DrudeForce", "LCPOForce")


class SystemPatchError(ValueError):
    pass


def _keys(p, required, optional=()):
    bad = sorted(set(p) - {"op", *required, *optional})
    miss = [k for k in required if k not in p]
    if bad or miss:
        raise SystemPatchError(f"{p.get('op')}: " + "; ".join(([f"unknown keys {bad}"] if bad else []) + ([f"missing {miss}"] if miss else [])))


def _atoms(p, system):
    a, n = p["atoms"], system.getNumParticles()
    if not isinstance(a, (list, tuple)) or not a or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n for i in a):
        raise SystemPatchError(f"{p['op']}: atoms must be a non-empty list of atom indices below {n}")
    if len(set(a)) != len(a):
        raise SystemPatchError(f"{p['op']}: atoms has duplicates")
    return sorted(a)


def _forces(system):
    return [(i, system.getForce(i)) for i in range(system.getNumForces())]


def _type(f):
    return type(f).__name__


def _ignored(p):
    ig = p.get("ignore", [])
    if not isinstance(ig, (list, tuple)) or not all(isinstance(x, str) for x in ig):
        raise SystemPatchError(f"{p['op']}: ignore must be a list of force class names")
    return set(ig)


def _mask_region_bonded(system, p):
    _keys(p, ("atoms",), ("mode", "force_types", "ignore"))
    region, mode = set(_atoms(p, system)), p.get("mode", "internal")
    if mode not in ("internal", "touching"):
        raise SystemPatchError(f"mask_region_bonded: mode must be internal or touching; got {mode!r}")
    types, ignore = list(p.get("force_types", _BONDED)), _ignored(p)
    bad = [t for t in types if t not in _BONDED]
    if bad:
        raise SystemPatchError(f"mask_region_bonded: cannot mask {bad} (can: {list(_BONDED)})")
    hit = (lambda at: all(a in region for a in at)) if mode == "internal" else (lambda at: any(a in region for a in at))  # noqa: E731
    masked, skipped = [], {}
    for i, f in _forces(system):
        t = _type(f)
        if t in _BONDED:
            num, getter, setter, at_slice = _TERMS[t]
            count, get, put = getattr(f, num)(), getattr(f, getter), getattr(f, setter)
            found = []
            zero_maps = {}
            for k in range(count):
                q = list(get(k))
                if not hit(q[at_slice]):
                    continue
                found.append(k)
                if t not in types:
                    continue
                if t == "HarmonicBondForce":
                    q[3] = 0.0
                elif t == "HarmonicAngleForce":
                    q[4] = 0.0
                elif t == "PeriodicTorsionForce":
                    q[6] = 0.0
                elif t == "RBTorsionForce":
                    q[4:10] = [0.0] * 6
                else:  # CMAP:换成同样大小的全零表
                    size = int(f.getMapParameters(q[0])[0])
                    if size not in zero_maps:
                        zero_maps[size] = f.addMap(size, [0.0] * (size * size))
                    q[0] = zero_maps[size]
                put(k, *q)
            if found and t in types:
                masked.append({"force": i, "type": t, "terms": found, "of": count})
            elif found and t in ignore:
                skipped[f"{i} {t}"] = len(found)
            elif found:
                raise SystemPatchError(f"mask_region_bonded: force {i} ({t}) has {len(found)} terms in the region, but it is neither in "
                                       "force_types nor in ignore")
        elif t in _OTHER_BONDED:
            num, atoms_of = _OTHER_BONDED[t]
            n_in = sum(hit(list(atoms_of(f, k))) for k in range(getattr(f, num)()))
            if n_in and t not in ignore:
                raise SystemPatchError(f"mask_region_bonded: force {i} ({t}, {f.getName()!r}) has {n_in} terms in the region and cannot be "
                                       "masked here; handle it yourself or list it in ignore")
            if n_in:
                skipped[f"{i} {t}"] = n_in
    cons = sum(1 for k in range(system.getNumConstraints()) if hit(system.getConstraintParameters(k)[:2]))
    return {"masked": masked, "ignored": skipped, "constraints_in_region": cons}


def _value(x):
    return float(x._value) if hasattr(x, "_value") else float(x)


def _add_nonbonded_exclusions(system, p):
    _keys(p, ("atoms",), ("on_conflict", "ignore"))
    atoms, policy, ignore = _atoms(p, system), p.get("on_conflict", "error"), _ignored(p)
    if policy not in ("error", "zero"):
        raise SystemPatchError(f"add_nonbonded_exclusions: on_conflict must be error or zero; got {policy!r}")
    region, out, seen = set(atoms), [], []
    for i, f in _forces(system):
        t = _type(f)
        if t == "NonbondedForce":
            have, conflicts = {}, []
            for k in range(f.getNumExceptions()):
                a, b, q, _s, e = f.getExceptionParameters(k)
                if a in region and b in region:
                    have[min(a, b), max(a, b)] = k
                    if _value(q) != 0.0 or _value(e) != 0.0:
                        conflicts.append(k)
            off = [k for k in range(f.getNumExceptionParameterOffsets()) if f.getExceptionParameterOffset(k)[1] in have.values()]
            if off:
                raise SystemPatchError(f"add_nonbonded_exclusions: force {i} has parameter offsets on exceptions inside the region; "
                                       "they would bring the interaction back")
            if conflicts and policy == "error":
                a, b = f.getExceptionParameters(conflicts[0])[:2]
                raise SystemPatchError(f"add_nonbonded_exclusions: force {i} already has {len(conflicts)} non-zero exceptions inside the "
                                       f"region (first: atoms {a}, {b}); on_conflict: zero sets them to zero")
            for k in conflicts:
                a, b = f.getExceptionParameters(k)[:2]
                f.setExceptionParameters(k, a, b, 0.0, 1.0, 0.0)
            added = 0
            for x, a in enumerate(atoms):
                for b in atoms[x + 1:]:
                    if (a, b) not in have:
                        f.addException(a, b, 0.0, 1.0, 0.0)
                        added += 1
            out.append({"force": i, "type": t, "added": added, "zeroed": len(conflicts), "already": len(have) - len(conflicts)})
            seen.append(t)
        elif t == "CustomNonbondedForce":
            have = {tuple(sorted(f.getExclusionParticles(k))) for k in range(f.getNumExclusions())}
            added = 0
            for x, a in enumerate(atoms):
                for b in atoms[x + 1:]:
                    if (a, b) not in have:
                        f.addExclusion(a, b)
                        added += 1
            out.append({"force": i, "type": t, "added": added, "zeroed": 0, "already": len(atoms) * (len(atoms) - 1) // 2 - added})
            seen.append(t)
        elif t in _OTHER_NONBONDED and t not in ignore:
            raise SystemPatchError(f"add_nonbonded_exclusions: force {i} ({t}) also acts between atoms of the region and is not handled "
                                   "here; handle it yourself or list it in ignore")
    if not seen:
        raise SystemPatchError("add_nonbonded_exclusions: the System has no NonbondedForce or CustomNonbondedForce")
    return {"pairs": len(atoms) * (len(atoms) - 1) // 2, "forces": out}


SWITCHED, SUBTRACTED = "switched_mm:", "subtracted_mm:"   # switch_region_mm、subtract_region_mm 加的力的名字前缀
_COULOMB = 138.93545764438198   # OpenMM 的 ONE_4PI_EPS0,kJ nm/(mol e²)


def _count(f) -> int:
    return next(getattr(f, n)() for n in ("getNumBonds", "getNumAngles", "getNumTorsions") if hasattr(f, n))


def subtracted_atoms(system) -> set:
    """subtract_region_mm 加的力涉及的原子。"""
    out = set()
    for _i, f in _forces(system):
        if f.getName().startswith(SUBTRACTED):
            get, n = next((getattr(f, g), n) for g, n in (("getBondParameters", 2), ("getAngleParameters", 3), ("getTorsionParameters", 4)) if hasattr(f, g))
            out |= {a for k in range(_count(f)) for a in list(get(k))[:n]}
    return out


def _lambda(op, name, value):
    """λ 的名字和初值 → 给自定义力加这个全局参数和对它的导数的函数。"""
    if not isinstance(name, str) or not name.isidentifier():
        raise SystemPatchError(f"{op}: parameter must be a name; got {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemPatchError(f"{op}: default must be a number; got {value!r}")

    def setup(f):
        f.addGlobalParameter(name, float(value))
        f.addEnergyParameterDerivative(name)
    return setup


def _switch_region_mm(system, p):
    _keys(p, ("atoms", "parameter"), ("default", "force_group"))
    atoms, name, value, group = _atoms(p, system), p["parameter"], p.get("default", 0.0), p.get("force_group")
    if group is None:
        busy = {f.getForceGroup() for _i, f in _forces(system)} | {f.getReciprocalSpaceForceGroup() for _i, f in _forces(system) if hasattr(f, "getReciprocalSpaceForceGroup")}
        group = next((g for g in range(31, 0, -1) if g not in busy), 0)
    setup = _lambda(p["op"], name, value)
    if not isinstance(group, int) or isinstance(group, bool) or not 0 <= group <= 31:
        raise SystemPatchError(f"switch_region_mm: force_group must be an integer in [0, 31]; got {group!r}")
    new = _region_copy(system, p["op"], atoms, f"(1-{name})", setup, SWITCHED, group)
    masked = _mask_region_bonded(system, {"op": p["op"], "atoms": atoms})
    excluded = _add_nonbonded_exclusions(system, {"op": p["op"], "atoms": atoms, "on_conflict": "zero"})
    added = [{"force": system.addForce(f), "name": f.getName(), "terms": _count(f)} for f in new]
    return {"parameter": name, "default": float(value), "force_group": group, "added": added, "removed": {"bonded": masked, "nonbonded": excluded}}


def _subtract_region_mm(system, p):
    _keys(p, ("atoms", "force_group"), ("parameter", "default"))
    atoms, group, name, value = _atoms(p, system), p["force_group"], p.get("parameter"), p.get("default", 0.0)
    if name is None and "default" in p:
        raise SystemPatchError("subtract_region_mm: default needs parameter")
    factor, setup = ("(-1)", lambda f: None) if name is None else (f"(-{name})", _lambda(p["op"], name, value))
    if not isinstance(group, int) or isinstance(group, bool) or not 0 <= group <= 31:
        raise SystemPatchError(f"subtract_region_mm: force_group must be an integer in [0, 31]; got {group!r}")
    same = [f"{i} ({_type(f)})" for i, f in _forces(system) if group in (f.getForceGroup(), f.getReciprocalSpaceForceGroup() if hasattr(f, "getReciprocalSpaceForceGroup") else -1)
            and not f.getName().startswith(SUBTRACTED)]
    if same:
        raise SystemPatchError(f"subtract_region_mm: force_group {group} already holds {', '.join(same)}: the group must only hold the model and this correction")
    if subtracted_atoms(system) & set(atoms):
        raise SystemPatchError("subtract_region_mm: the MM of some of these atoms is already subtracted")
    new = _region_copy(system, p["op"], atoms, factor, setup, SUBTRACTED, group)
    return {**({} if name is None else {"parameter": name, "default": float(value)}), "force_group": group, "added": [{"force": system.addForce(f), "name": f.getName(), "terms": _count(f)} for f in new]}


def _region_copy(system, op, atoms, factor, setup, prefix, group) -> list:
    """区域内部的 MM(键项、库仑 + LJ)乘 factor 的一份拷贝:自定义力的列表。只读 system。setup(f):给新力加参数。"""
    import openmm as mm
    region, new, nonbonded = set(atoms), {}, []

    def force(key, cls, expression, params, periodic):
        if (key, periodic) not in new:
            f = cls(f"{factor}*({expression.split(';')[0]})" + "".join(";" + x for x in expression.split(";")[1:]))
            setup(f)
            [(f.addPerBondParameter if hasattr(f, "addPerBondParameter") else f.addPerAngleParameter if hasattr(f, "addPerAngleParameter") else f.addPerTorsionParameter)(q)
             for q in params]
            f.setUsesPeriodicBoundaryConditions(periodic)
            f.setName(prefix + key)
            f.setForceGroup(group)
            new[key, periodic] = f
        return new[key, periodic]
    for i, f in _forces(system):
        t = _type(f)
        if t in _BONDED:
            num, getter, _set, at = _TERMS[t]
            for k in range(getattr(f, num)()):
                q = list(getattr(f, getter)(k))
                if not set(q[at]) <= region:
                    continue
                v, pbc = [_value(x) for x in q[at.stop:]], f.usesPeriodicBoundaryConditions()
                if t == "HarmonicBondForce" and v[1] != 0:
                    force("bonds", mm.CustomBondForce, "0.5*k*(r-r0)^2", ("r0", "k"), pbc).addBond(*q[at], v)
                elif t == "HarmonicAngleForce" and v[1] != 0:
                    force("angles", mm.CustomAngleForce, "0.5*k*(theta-theta0)^2", ("theta0", "k"), pbc).addAngle(*q[at], v)
                elif t == "PeriodicTorsionForce" and v[2] != 0:
                    force("torsions", mm.CustomTorsionForce, "k*(1+cos(n*theta-phase))", ("n", "phase", "k"), pbc).addTorsion(*q[at], v)
                elif t == "RBTorsionForce" and any(v):
                    force("rb_torsions", mm.CustomTorsionForce, "c0+x*(c1+x*(c2+x*(c3+x*(c4+x*c5))));x=-cos(theta)", [f"c{n}" for n in range(6)], pbc).addTorsion(*q[at], v)
                elif t == "CMAPTorsionForce" and any(_value(x) != 0 for x in f.getMapParameters(q[0])[1]):
                    raise SystemPatchError(f"{op}: force {i} (CMAPTorsionForce) has terms in the region; there is no scaled form of it")
        elif t == "CustomNonbondedForce":
            raise SystemPatchError(f"{op}: force {i} (CustomNonbondedForce) cannot be scaled inside the region")
        elif t == "NonbondedForce":
            nonbonded.append((i, f))
    if len(nonbonded) != 1:
        raise SystemPatchError(f"{op}: needs exactly one NonbondedForce; the System has {len(nonbonded)}")
    (i, nb), = nonbonded
    method = nb.getNonbondedMethod()
    if method not in (nb.NoCutoff, nb.Ewald, nb.PME):
        raise SystemPatchError(f"{op}: force {i}: only NoCutoff, Ewald and PME are handled (method {method})")
    if any(nb.getParticleParameterOffset(k)[1] in region for k in range(nb.getNumParticleParameterOffsets())):
        raise SystemPatchError(f"{op}: force {i} has parameter offsets on atoms of the region")
    pairs, own = {}, {a: [_value(x) for x in nb.getParticleParameters(a)] for a in atoms}
    for x, a in enumerate(atoms):
        for b in atoms[x + 1:]:
            (qa, sa, ea), (qb, sb, eb) = own[a], own[b]
            pairs[a, b] = [qa * qb, 0.5 * (sa + sb), (ea * eb) ** 0.5, 1.0]
    for k in range(nb.getNumExceptions()):   # 1-4 等:用 exception 自己的参数,OpenMM 对它们不截断
        a, b, *v = nb.getExceptionParameters(k)
        if a in region and b in region:
            pairs[min(a, b), max(a, b)] = [_value(x) for x in v] + [0.0]
    shape = "1"   # 普通原子对的 LJ 照 NonbondedForce 截断、开关;库仑不截断:PME 里 exception 去掉的是整个 1/r
    if method != nb.NoCutoff:
        rc = _value(nb.getCutoffDistance())
        shape = f"step({rc!r}-r)"
        if nb.getUseSwitchingFunction():
            rs = _value(nb.getSwitchingDistance())
            shape += f"*select(step(r-{rs!r}),1-y^3*(10-y*(15-6*y)),1);y=(r-{rs!r})/{rc - rs!r}"
    pbc = nb.usesPeriodicBoundaryConditions()
    for (a, b), v in sorted(pairs.items()):
        if v[0] != 0 or v[2] != 0:
            force("nonbonded", mm.CustomBondForce, f"{_COULOMB!r}*qq/r+4*eps*z*(z-1)*(1-cut+cut*s);z=(sig/r)^6;s={shape}", ("qq", "sig", "eps", "cut"), pbc).addBond(a, b, v)
    if not new:
        raise SystemPatchError(f"{op}: the region has no MM terms inside")
    return list(new.values())


def _find(system, name, op):
    """力的下标:下标、下标字符串、唯一的类名或 getName()。"""
    n = system.getNumForces()
    if isinstance(name, int) or (isinstance(name, str) and name.isdigit()):
        if not 0 <= int(name) < n:
            raise SystemPatchError(f"{op}: no force {name} (the System has {n})")
        return int(name)
    k = [i for i, f in _forces(system) if name in (_type(f), f.getName())]
    if len(k) != 1:
        raise SystemPatchError(f"{op}: {len(k)} forces match {name!r}" + (f" ({k}); give the index" if k else ""))
    return k[0]


def _replace_force(system, p, dry):
    import openmm as mm
    _keys(p, ("target_type", "replacement"), ("target_index", "preserve_group"))
    from molink.compose import MANIFESTS
    from molink.forces import resolve_builder
    from molink.forces.admission import _hir, check_force_admission, load_declaration
    from molink.manifest import load_manifest, validate_manifest
    import os
    r = p["replacement"]
    if not isinstance(r, dict) or set(r) - {"manifest", "instance"} or not isinstance(r.get("manifest"), str):
        raise SystemPatchError("replace_force: replacement must be {\"manifest\": name or path, \"instance\": {...}}")
    k = _find(system, p["target_index"] if "target_index" in p else p["target_type"], "replace_force")
    old = system.getForce(k)
    if _type(old) != p["target_type"]:
        raise SystemPatchError(f"replace_force: force {k} is a {_type(old)}, not {p['target_type']}")
    named = os.path.join(MANIFESTS, r["manifest"] + ".yaml")
    path = named if os.path.isfile(named) else r["manifest"]
    m, inst = load_manifest(path), dict(r.get("instance") or {})
    res = validate_manifest(m, subject=str(m.get("name")))
    if not res.ok or m.get("kind") != "force_provider":
        raise SystemPatchError(f"replace_force: {path}: {'not a force_provider' if res.ok else res.summary()}")
    adm = check_force_admission(m, path, inst)
    plugins = _hir()[0]
    bad = plugins.check_replacement(p["target_type"], m, load_declaration(path, inst) if inst.get("admission") else None)
    if bad:
        raise SystemPatchError("replace_force: refused by HamiltonianIR: " + "; ".join(f"{f.code} {f.message}" for f in bad))
    group = old.getForceGroup() if p.get("preserve_group", True) else int(inst.get("force_group") or 0)
    out = {"removed": {"force": k, "type": _type(old), "name": old.getName(), "force_group": old.getForceGroup()},
           "module": m["name"], "admission": adm["status"], "force_group": group}
    if dry:  # 试跑:只查到这里,模块的 Force 等真正改的时候再建(builder 可能要装模型)
        system.removeForce(k)
        system.addForce(mm.CustomExternalForce("0"))  # 占位:后面的补丁可以按下标指到新力(一个模块一个力时)
        return out
    new = resolve_builder(m)(inst, system)
    new = list(new) if isinstance(new, (list, tuple)) else [new]
    system.removeForce(k)
    for f in new:
        f.setForceGroup(group)
    out["added"] = [system.addForce(f) for f in new]
    return out


def _assign_force_groups(system, p):
    _keys(p, ("mapping",), ("allow_shared",))
    if not isinstance(p["mapping"], dict) or not p["mapping"]:
        raise SystemPatchError("assign_force_groups: mapping must be {force: group}")
    new = {}
    for name, g in p["mapping"].items():
        if not isinstance(g, int) or isinstance(g, bool) or not 0 <= g <= 31:
            raise SystemPatchError(f"assign_force_groups: {name}: group {g!r} must be an integer in [0, 31]")
        k = _find(system, name, "assign_force_groups")
        if k in new:
            raise SystemPatchError(f"assign_force_groups: force {k} is named twice")
        new[k] = g
    final = {i: new.get(i, f.getForceGroup()) for i, f in _forces(system)}
    if not p.get("allow_shared", False):
        for k, g in new.items():
            same = [i for i, h in final.items() if h == g and i != k]
            if same:
                raise SystemPatchError(f"assign_force_groups: group {g} of force {k} ({_type(system.getForce(k))}) is also the group of "
                                       + ", ".join(f"{i} ({_type(system.getForce(i))})" for i in same)
                                       + "; allow_shared: true if that is intended")
    old = {i: system.getForce(i).getForceGroup() for i in new}
    for k, g in new.items():
        system.getForce(k).setForceGroup(g)
    return {"groups": {str(k): [old[k], g] for k, g in sorted(new.items())}}


_OPS = {"mask_region_bonded": lambda s, p, dry: _mask_region_bonded(s, p),
        "add_nonbonded_exclusions": lambda s, p, dry: _add_nonbonded_exclusions(s, p),
        "switch_region_mm": lambda s, p, dry: _switch_region_mm(s, p),
        "subtract_region_mm": lambda s, p, dry: _subtract_region_mm(s, p),
        "replace_force": _replace_force,
        "assign_force_groups": lambda s, p, dry: _assign_force_groups(s, p)}


def _run(system, patches, dry):
    out = []
    for n, p in enumerate(patches):
        if not isinstance(p, dict) or p.get("op") not in _OPS:
            raise SystemPatchError(f"patch {n}: op must be one of {sorted(_OPS)}; got {p.get('op') if isinstance(p, dict) else p!r}")
        try:
            out.append({"op": p["op"], **_OPS[p["op"]](system, copy.deepcopy(p), dry)})
        except SystemPatchError as e:
            raise SystemPatchError(f"patch {n}: {e}") from None
    return out


def _inventory(system):
    return [{"type": _type(f), "name": f.getName(), "force_group": f.getForceGroup()} for _i, f in _forces(system)]


def apply_patches(system, patches: list) -> dict:
    """按顺序执行 patches,返回 record;先在副本上试跑,不通过时抛 SystemPatchError,system 不变。"""
    import openmm as mm
    if not isinstance(patches, (list, tuple)):
        raise SystemPatchError("patches must be a list")
    _run(mm.XmlSerializer.clone(system), patches, dry=True)
    before = _inventory(system)
    results = _run(system, patches, dry=False)
    return json.loads(json.dumps({"molink_system_patch": FORMAT, "patches": list(patches), "results": results,
                                  "forces_before": before, "forces_after": _inventory(system)}))
