"""Independent scalar oracle for the ADR-005 table operators.

Like tests/oracle.py: NO imports from src/. It walks the raw schema-v0.2
document dict, uses plain Python loops and math, its own geometry, and a
different dihedral formula (b1, b2, b3 form) from the kernels, so a shared
mistake between the importer, the binder and the vectorized kernels does
not cancel out. Vacuum only, energies only.
"""

from __future__ import annotations

import math


def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _dihedral(p0, p1, p2, p3):
    """IUPAC dihedral: b1 = p1-p0, b2 = p2-p1, b3 = p3-p2."""
    b1, b2, b3 = _sub(p1, p0), _sub(p2, p1), _sub(p3, p2)
    n1, n2 = _cross(b1, b2), _cross(b2, b3)
    x = _dot(n1, n2)
    y = _norm(b2) * _dot(b1, n2)
    return math.atan2(y, x)


def oracle_term_energies(doc: dict, positions) -> dict[str, float]:
    """Energy of every table term of a v0.2 document, by term name."""
    index = {p["id"]: i for i, p in enumerate(doc["particles"])}
    pos = [list(map(float, row)) for row in positions]
    params = {p["name"]: p["value"][0] for p in doc.get("parameters", [])}
    out = {}
    for term in doc["energy_terms"]:
        table = term.get("table")
        if table is None:
            continue
        op = term["operator"]
        rows = [[index[a] for a in row] for row in table["atoms"]]
        vals = table["values"]
        e = 0.0
        if op == "harmonic_bond_table":
            for (i, j), (k, r0) in zip(rows, vals):
                r = _norm(_sub(pos[j], pos[i]))
                e += 0.5 * k * (r - r0) ** 2
        elif op == "harmonic_angle_table":
            for (i, j, k_), (k, t0) in zip(rows, vals):
                a, b = _sub(pos[i], pos[j]), _sub(pos[k_], pos[j])
                c = _dot(a, b) / (_norm(a) * _norm(b))
                t = math.acos(max(-1.0, min(1.0, c)))
                e += 0.5 * k * (t - t0) ** 2
        elif op == "periodic_torsion_table":
            for (i, j, k_, l_), (n, ph, k) in zip(rows, vals):
                phi = _dihedral(pos[i], pos[j], pos[k_], pos[l_])
                e += k * (1.0 + math.cos(n * phi - ph))
        elif op == "nonbonded_lb_nocutoff":
            ke = params[term["parameter_refs"][0]]
            parts = doc["particles"]
            exc = {}
            for (i, j), v in zip(rows, vals):
                exc[(min(i, j), max(i, j))] = v
            nat = len(parts)
            for i in range(nat):
                for j in range(i + 1, nat):
                    r = _norm(_sub(pos[j], pos[i]))
                    if (i, j) in exc:
                        qq, s, ep = exc[(i, j)]
                    else:
                        qq = parts[i]["charge"][0] * parts[j]["charge"][0]
                        s = 0.5 * (parts[i]["lj_sigma"][0]
                                   + parts[j]["lj_sigma"][0])
                        ep = math.sqrt(parts[i]["lj_epsilon"][0]
                                       * parts[j]["lj_epsilon"][0])
                    sr6 = (s / r) ** 6
                    e += 4.0 * ep * (sr6 * sr6 - sr6) + ke * qq / r
        else:
            raise ValueError(f"oracle does not know operator {op!r}")
        out[term["name"]] = e
    return out
