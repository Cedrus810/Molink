"""TYK2–ejm_31(experiments/2026-12-22_tyk2_mlmm,34078 原子)只有 System 和坐标:由质量认元素,由键和约束连成分子,在肽键处分残基,
用 ff14SB 模板认残基名和原子名,得到 OpenMM Topology。残基号是链上的顺序(从 0 起),不是 TYK2 的天然编号。
python tyk2.py:列出配体 0.45 nm 内的残基(out/equil_sm_120.npz,纯 MM 平衡 50 ps 后的坐标)。"""
import json
import os

import numpy as np
import openmm as mm
from openmm import app

H = os.path.dirname(os.path.abspath(__file__))
T = f"{H}/../2026-12-22_tyk2_mlmm"
LIG = json.load(open(f"{T}/models/region.json"))
BOX = np.load(f"{T}/models/box.npy")


def system():
    return mm.XmlSerializer.deserialize(open(f"{T}/models/system_mm.xml").read())


def coords():
    z = np.load(f"{T}/out/equil_sm_120.npz")
    return z["x"], z["v"]


def topology(s):
    n = s.getNumParticles()
    mass = [s.getParticleMass(i)._value for i in range(n)]
    pairs = {tuple(sorted(s.getConstraintParameters(k)[:2])) for k in range(s.getNumConstraints())}
    for f in s.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            pairs |= {tuple(sorted(f.getBondParameters(k)[:2])) for k in range(f.getNumBonds())}
    near = [[] for _ in range(n)]
    isH = [abs(m - 1.008) < 0.02 or abs(m - 3.0) < 0.05 for m in mass]
    pairs = {p for p in pairs if not (isH[p[0]] and isH[p[1]])}          # 水的 H–H 约束不是键
    for i, j in pairs:
        near[i].append(j)
        near[j].append(i)
    el, ref = [None] * n, {k: app.Element.getBySymbol(k).mass._value for k in ("C", "N", "O", "S", "Na", "Cl", "K")}
    for i in range(n):                                                    # HMR 从重原子扣掉的质量加回去
        m = mass[i] + sum(mass[j] - 1.008 for j in near[i] if isH[j])
        el[i] = "H" if isH[i] else min(ref, key=lambda k: abs(ref[k] - m))
        assert isH[i] or abs(ref[el[i]] - m) < 0.05, (i, m)
    assert [el[i] for i in LIG["atoms"]] == LIG["symbols"]

    def peptide(i, j):                                                    # C(=O)–N,且 N 还连着别的 C(侧链酰胺的 N 只连 H)
        if {el[i], el[j]} != {"C", "N"}:
            return False
        c, k = (i, j) if el[i] == "C" else (j, i)
        return any(el[o] == "O" and len(near[o]) == 1 for o in near[c]) and any(el[x] == "C" and x != c for x in near[k])
    lig, res, group = set(LIG["atoms"]), [-1] * n, []
    for i in range(n):
        if res[i] < 0:
            res[i], stack = len(group), [i]
            group.append([])
            while stack:
                a = stack.pop()
                group[-1].append(a)
                for b in near[a]:
                    if res[b] < 0 and (a in lig or not peptide(a, b)):
                        res[b] = res[i]
                        stack.append(b)
    top, atoms = app.Topology(), {}
    chain = top.addChain()
    for g in group:
        assert sorted(g) == list(range(min(g), max(g) + 1)), "残基的原子下标不连续"
        s_ = sorted(el[a] for a in g)
        name = "LIG" if g[0] in lig else "HOH" if s_ == ["H", "H", "O"] else s_[0].upper() if len(g) == 1 else "UNK"
        r = top.addResidue(name, chain)
        for a in sorted(g):
            atoms[a] = top.addAtom(el[a], app.Element.getBySymbol(el[a]), r)
    for i, j in sorted(pairs):
        top.addBond(atoms[i], atoms[j])
    ff = app.ForceField("amber14/protein.ff14SB.xml")
    bonded = ff._buildBondedToAtomList(top)
    for r in top.residues():
        if r.name == "UNK":
            t, m = ff._getResidueTemplateMatches(r, bonded)
            assert t is not None, f"residue {r.index}: no ff14SB template"
            r.name = t.name
            for a, k in zip(r.atoms(), m):
                a.name = t.atoms[k].name
    return top


if __name__ == "__main__":
    s = system()
    top = topology(s)
    x, _ = coords()
    q = next([f.getParticleParameters(i)[0]._value for i in range(s.getNumParticles())] for f in s.getForces() if isinstance(f, mm.NonbondedForce))
    R = list(top.residues())
    prot = [r for r in R if r.name not in ("HOH", "LIG", "NA", "CL", "K")]
    print(len(R), "residues; protein:", len(prot), " ".join(r.name for r in prot))
    L, inv = [a for a, e in zip(LIG["atoms"], LIG["symbols"]) if e != "H"], np.linalg.inv(BOX)
    for r in prot:
        d = np.array([[x[a.index] - x[l] for l in L] for a in r.atoms() if a.element.symbol != "H"])
        f = d @ inv
        d = np.linalg.norm((f - np.round(f)) @ BOX, axis=-1)
        if d.min() < 0.45:
            print(f"{r.index:4d} {r.name:4s} next {R[r.index + 1].name:4s} atoms {len(list(r.atoms())):2d} charge {sum(q[a.index] for a in r.atoms()):+.3f} nearest {d.min():.3f} nm ({[a.name for a in r.atoms() if a.element.symbol != 'H'][int(d.min(axis=1).argmin())]})")
