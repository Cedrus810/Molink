"""让 JAX 模型只作用在 System 的一部分原子上(2026-12-22;docs/DESIGN_2026-12-22_REGION_MODEL.md)。

区域文件(JSON):{"n_system": System 粒子数, "atoms": [System 原子下标…], "symbols": [元素…]};atoms 的顺序就是模型看到的原子顺序。
  python 里:molink.jaxmlp.region.write(path, topology, atoms)
  导出:    python -m molink.jaxmlp.export --region <文件> --periodic …(代替 --symbols / --cfg)
导出的函数收全体系的坐标,只把区域内的边交给模型;力、每原子能量按 System 的原子数返回,区域外为 0。
区域切断共价键时(如只取蛋白的侧链),每根切断的键在里面的原子上补一个 H(链接原子;2026-12-23):write(…, links=True)。
它不是 System 的原子:位置 = 里面的原子 + 固定距离 × 指向外面原子的方向,受的力自动分到这两个原子上。区域文件多一个键
"links": [{"inside", "outside", "distance_nm"}…]。
几个区域(2026-12-23):每个区域各导出一份;区域有重叠时用 overlap_terms 得到各项的权重。几个区域可以共用一张边表
(--shared-edges / --shared-vec 加 --superset-capacity)。
"""
from __future__ import annotations

import json
import warnings


def check(r: dict, where="region") -> dict:
    n, a, s = r.get("n_system"), r.get("atoms"), r.get("symbols")
    ints = isinstance(a, list) and a and all(isinstance(i, int) and not isinstance(i, bool) for i in a)
    if not isinstance(n, int) or not ints or not isinstance(s, list) or len(s) != len(a):
        raise ValueError(f"{where}: needs n_system, atoms (a non-empty list) and symbols (one per atom)")
    if len(set(a)) != len(a) or min(a) < 0 or max(a) >= n:
        raise ValueError(f"{where}: atoms must be distinct indices in [0, {n})")
    out, links = {"n_system": n, "atoms": list(a), "symbols": [str(x) for x in s]}, r.get("links") or []
    for k in links:
        if not isinstance(k, dict) or set(k) != {"inside", "outside", "distance_nm"} or k["inside"] not in a or k["outside"] in a \
                or not isinstance(k["outside"], int) or isinstance(k["outside"], bool) or not 0 <= k["outside"] < n \
                or isinstance(k["distance_nm"], bool) or not isinstance(k["distance_nm"], (int, float)) or not 0 < k["distance_nm"] < float("inf"):
            raise ValueError(f"{where}: a link needs inside (an atom of the region), outside (an atom not in it) and distance_nm > 0; got {k!r}")
    if len({(k["inside"], k["outside"]) for k in links}) != len(links):
        raise ValueError(f"{where}: the same bond is linked twice")
    return {**out, "links": [dict(k) for k in links]} if links else out


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return check(json.load(fh), path)


# 里面的原子 → 链接 H 的距离。C–H 1.09 Å 是 Amber QM/MM 的缺省值(lnk_dis);N–H 1.01 Å 是 ff14SB 主链 N–H 的键长
# (OpenMM amber14/protein.ff14SB.xml,protein-H–protein-N)。别的元素由调用方给
LINK_NM = {"C": 0.109, "N": 0.101}


def write(path: str, topology, atoms, links: bool = False, link_distance_nm: float | dict | None = None) -> dict:
    """由 OpenMM Topology 写区域文件。有共价键跨出区域时报错(点名原子);links=True 时改为每根补一个链接 H。
    该切在非极性的单键上(如 CA–CB);切在哪里由调用方定,这里不判断。整个残基进区域时原子用 peptide_atoms 取。
    link_distance_nm:一个数用在全部切断的键上;{元素: nm} 按里面那个原子的元素给,没给的用 LINK_NM。"""
    al = list(topology.atoms())
    atoms = [int(i) for i in atoms]
    r = check({"n_system": len(al), "atoms": atoms, "symbols": [al[i].element.symbol if al[i].element is not None else "?" for i in atoms
                                                              if 0 <= i < len(al)]}, "region")
    inside = set(atoms)
    cut = [(b[0].index, b[1].index) for b in topology.bonds() if (b[0].index in inside) != (b[1].index in inside)]
    if cut and not links:
        raise ValueError(f"region: {len(cut)} covalent bond(s) cross the boundary, e.g. atoms {cut[0]}; take whole molecules, or links=True to cap them with H")
    if "?" in r["symbols"]:
        raise ValueError(f"region: atom {atoms[r['symbols'].index('?')]} has no element")
    if cut:
        given = link_distance_nm if isinstance(link_distance_nm, dict) else None
        new, table = [], {**LINK_NM, **(given or {})}
        for x, y in cut:
            q, m = (x, y) if x in inside else (y, x)
            d = table.get(al[q].element.symbol) if given is not None or link_distance_nm is None else link_distance_nm
            if d is None:
                raise ValueError(f"region: the cut bond {q}-{m} ends on {al[q].element.symbol} inside the region: no usual distance to H, give link_distance_nm")
            new.append({"inside": q, "outside": m, "distance_nm": float(d)})
        r = check({**r, "links": new}, "region")
        ends = [k["outside"] for k in new]
        twice = sorted({m for m in ends if ends.count(m) > 1})
        if twice:
            warnings.warn(f"region: atom(s) {twice} outside the region carry more than one link H (cut on several sides): these H sit close to each other; "
                          "take the atom into the region or move the cut", stacklevel=2)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(r, fh)
    return r


def peptide_atoms(topology, residues) -> list:
    """蛋白残基(Topology 的残基序号)进区域时该取的原子:残基本身,加两侧肽键的另一半 —— 前一个残基的 C、O,后一个残基的 N 和它的 H。
    这样切在前面的 CA–C 和后面的 N–CA 上,肽键不切;再用 write(…, links=True) 补 H。后一个残基是脯氨酸时它的 N 上补两个 H(切 N–CA、N–CD)。
    侧链之间的共价键(二硫键)不处理,write 会点名。返回升序的 System 下标。"""
    want, al = {int(i) for i in residues}, list(topology.atoms())
    n = topology.getNumResidues()
    for i in sorted(want):
        if not 0 <= i < n:
            raise ValueError(f"region: residue {i} is not in [0, {n})")
    near = {}
    for b in topology.bonds():
        near.setdefault(b[0].index, []).append(b[1].index)
        near.setdefault(b[1].index, []).append(b[0].index)
    out = {a.index for a in al if a.residue.index in want}
    for i in sorted(out):
        for j in near.get(i, ()):
            if j in out or al[j].residue.index in want or {al[i].name, al[j].name} != {"C", "N"}:
                continue
            el = "O" if al[j].name == "C" else "H"
            out |= {j} | {k for k in near[j] if al[k].element is not None and al[k].element.symbol == el}
    return sorted(out)


def ranges(atoms) -> str:
    """原子集合 → 升序区间串 "0-21,50"(共享边契约的 atoms 键,docs/MODULE_DATAFLOW_DESIGN.md §13)。"""
    a, out = sorted({int(i) for i in atoms}), []
    for i in a:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(str(p) if p == q else f"{p}-{q}" for p, q in out)


def overlap_terms(regions: dict) -> list:
    """{名字: 原子} → [{"regions": [名字…], "atoms": […], "weight": ±k}]:容斥,任一区域内的每个原子对(和多体项)恰好算一次。
    没有重叠时就是各区域、权重 1。每一项各导出一个模型,组合配置里写上 weight。"""
    terms = {}
    for atoms in regions.values():
        a = frozenset(int(i) for i in atoms)
        add = {a: 1} if a else {}
        for s, c in terms.items():
            if s & a:
                add[s & a] = add.get(s & a, 0) - c
        for s, c in add.items():
            terms[s] = terms.get(s, 0) + c
        terms = {s: c for s, c in terms.items() if c}
    given = {frozenset(int(i) for i in v): [int(i) for i in v] for v in regions.values()}
    return [{"regions": [n for n, v in regions.items() if s <= {int(i) for i in v}], "atoms": given.get(s, sorted(s)), "weight": c}
            for s, c in terms.items()]


class RegionModel:
    """适配器包装:System 下标 → 模型下标。模型的边由 make_fn(member=…) 先筛成区域内的。"""

    def __init__(self, model, region: dict):
        import numpy as np
        self._m, self._atoms, self._n = model, np.asarray(region["atoms"]), int(region["n_system"])
        links, k = region.get("links") or [], len(self._atoms)
        table = np.zeros(self._n + len(links), np.int64)
        table[self._atoms] = np.arange(k)
        table[self._n:] = k + np.arange(len(links))   # 链接原子:System 里没有,编号接在后面;模型里也排在最后
        self.links = None
        if links:
            caps = self._n + np.arange(len(links))
            self.links = {"inside": np.array([x["inside"] for x in links]), "outside": np.array([x["outside"] for x in links]),
                          "distance": np.array([x["distance_nm"] for x in links], float),
                          "pairs": np.array([(a, c) for c in caps for a in self._atoms] + [(c, d) for c in caps for d in caps if c < d], np.int32)}
        self._owner = np.concatenate([self._atoms, self.links["inside"]]) if links else self._atoms   # 每原子能量:链接原子的记在它所连的原子上
        self._table = table
        self.member = np.zeros(self._n, bool)
        self.member[self._atoms] = True
        self.name = getattr(model, "name", "model")
        self.globals = getattr(model, "globals", None)
        self.globals_default = getattr(model, "globals_default", None)
        self.handles_padding = getattr(model, "handles_padding", False)
        if hasattr(model, "rcut_nm"):
            self.rcut_nm = model.rcut_nm
        # 只在模型有这些方法时才有:导出工具按方法判断形式与能不能给每原子能量
        for f in ("edge_energy", "edge_energy_atoms", "energy", "energy_atoms"):
            if hasattr(model, f):
                setattr(self, f, getattr(self, "_" + f))
        if hasattr(model, "reference_adapter"):
            self.reference_adapter = lambda: RegionModel(model.reference_adapter(), region)

    def _loc(self, i):
        import jax.numpy as jnp
        return jnp.asarray(self._table)[i]

    def _full(self, ea):
        import jax.numpy as jnp
        return jnp.zeros(self._n, ea.dtype).at[jnp.asarray(self._owner)].add(ea)

    def _positions(self, pos, box):
        """区域原子的坐标,后面接链接原子。切断的键取最小镜像(同按边形式):坐标可能是重新折回过盒子的。
        非周期时 box 是 1 nm 的单位盒,共价键远短于半个盒子,取镜像不起作用。"""
        import jax.numpy as jnp

        from molink.jaxmlp.export import inv3
        x = pos[self._atoms]
        if self.links is None:
            return x
        q = pos[self.links["inside"]]
        u = pos[self.links["outside"]] - q
        u = u - jnp.round(u @ inv3(box, jnp)) @ box
        return jnp.concatenate([x, q + jnp.asarray(self.links["distance"], pos.dtype)[:, None] * u / jnp.sqrt(jnp.sum(u * u, axis=1, keepdims=True))])

    def type_index(self, symbols):
        return self._m.type_index(symbols)

    def _edge_energy(self, src, dst, vec, mask, g):
        return self._m.edge_energy(self._loc(src), self._loc(dst), vec, mask, g)

    def _edge_energy_atoms(self, src, dst, vec, mask, g):
        e, ea = self._m.edge_energy_atoms(self._loc(src), self._loc(dst), vec, mask, g)
        return e, self._full(ea)

    def _energy(self, pos, box, g):
        return self._m.energy(self._positions(pos, box), box, g)

    def _energy_atoms(self, pos, box, g):
        e, ea = self._m.energy_atoms(self._positions(pos, box), box, g)
        return e, self._full(ea)


def mm_terms_inside(system, atoms) -> dict:
    """区域内部还留着的 MM 项(参数不为零的才算;system_patch 的 switch_region_mm 加的、随 λ 关掉的不算):{"bonded": {力类名: 项数}, "nonbonded_pairs": 没排除的原子对数, "constraints": n}。
    ML 替换 MM 时应当全是 0(约束除外);Δ-模型本来就叠在 MM 上,留着是对的。只数,不判断。"""
    import openmm as mm

    from molink.system_patch import _OTHER_BONDED, _TERMS, SUBTRACTED, SWITCHED, subtracted_atoms
    inside, bonded = set(atoms), {}
    if subtracted_atoms(system) & inside:   # subtract_region_mm:区域内的 MM 留着,另有一份负的抵消
        cons = sum(1 for i in range(system.getNumConstraints()) if set(system.getConstraintParameters(i)[:2]) <= inside)
        return {"bonded": {}, "nonbonded_pairs": 0, "constraints": cons}
    pairs_left = 0
    for f in system.getForces():
        name = type(f).__name__
        if f.getName().startswith((SWITCHED, SUBTRACTED)):
            continue
        if name in _TERMS:
            num, get, _set, sl = _TERMS[name]
            k = 0
            for i in range(getattr(f, num)()):
                p = list(getattr(f, get)(i))
                if not set(p[sl]) <= inside:
                    continue
                rest = p[:sl.start] + p[sl.stop:]
                if name == "CMAPTorsionForce":  # 只有图号,能量在图里
                    k += any(x != 0 for x in f.getMapParameters(rest[0])[1])
                elif name in ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce"):
                    k += rest[-1]._value != 0 if hasattr(rest[-1], "_value") else rest[-1] != 0
                else:
                    k += any((x._value if hasattr(x, "_value") else x) != 0 for x in rest)
        elif name in _OTHER_BONDED:
            num, atoms_of = _OTHER_BONDED[name]
            k = sum(set(atoms_of(f, i)) <= inside for i in range(getattr(f, num)()))
        else:
            if isinstance(f, mm.NonbondedForce):
                q = {i: [x._value for x in f.getParticleParameters(i)] for i in atoms}
                live = [i for i in atoms if q[i][0] != 0 or q[i][2] != 0]
                total = len(live) * (len(live) - 1) // 2
                for i in range(f.getNumExceptions()):
                    a, b, qq, _s, eps = f.getExceptionParameters(i)
                    if a in inside and b in inside:
                        total -= a in live and b in live
                        total += qq._value != 0 or eps._value != 0
                pairs_left += total
            continue
        if k:
            bonded[name] = int(k)
    cons = sum(1 for i in range(system.getNumConstraints()) if set(system.getConstraintParameters(i)[:2]) <= inside)
    return {"bonded": bonded, "nonbonded_pairs": int(pairs_left), "constraints": cons}
