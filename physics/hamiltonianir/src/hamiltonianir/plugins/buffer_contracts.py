"""Static comparison of shared-buffer contracts between compute modules (2026-12-22).

MOLINK modules that pass GPU buffers to each other state what a buffer means (cutoff, periodicity, atom set, units,
which edge list its rows belong to ...). The MOLINKForce plugin compares these statements when a Context is created;
this is the same comparison on plain data, so a composition is refused before any Context exists
(molink docs/MODULE_DATAFLOW_DESIGN.md §9, §11, §12). No module code runs here.

A module is a dict: {"name", "inputs": [buffer], "outputs": [buffer], "contracts": {buffer: {key: value}}}, optionally with
"weight" (1.0), "weight_parameter" ("") and "observe_only" (False) (molink docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md).
Rules (identical to AbiToolSCuda.cpp molinkCheckBufferContracts):
- every key a consumer states must be stated with the same value by the producer; a consumer without a contract for a
  buffer requires nothing;
- "rcut_nm" may be larger on the producer side only when the consumer states accepts_superset_rcut and the producer
  superset_allowed;
- "atoms" ("all", or ascending index ranges such as "0-21,50") may be a larger set on the producer side only when the consumer
  states accepts_superset_atoms and the producer superset_allowed;
- a producer contract with "reduce": "once" needs exactly one consumer that states the same; observe-only consumers of a module
  that runs in every evaluation are not counted;
- the weight a consumer reduces with ("reduce_weight", "reduce_weight_parameter") is the weight of the producing module, or 1
  for an observe-only reduction; a reducing module has no weight of its own.
"""
from __future__ import annotations

from typing import Any

from hamiltonianir.plugins.static_checks import AdmissionFinding

CHECK = "buffer_contract"


def _same(a: Any, b: Any) -> bool:
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if num(a) and num(b):
        return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
    return type(a) is type(b) and a == b


def _ranges(v: Any) -> list[tuple[int, int]]:
    """"0-21,50" -> [(0, 21), (50, 50)]; empty for anything else."""
    out = []
    for part in v.split(",") if isinstance(v, str) else ():
        a, dash, b = part.partition("-")
        if not a.isdigit() or (dash and not b.isdigit()):
            return []
        out.append((int(a), int(b) if dash else int(a)))
    return out


def _covers(give: Any, need: Any) -> bool:
    if give == "all":
        return True
    have, want = _ranges(give), _ranges(need)
    return bool(want) and all(any(a <= p and q <= b for a, b in have) for p, q in want)


def _fail(message: str, **metrics) -> AdmissionFinding:
    return AdmissionFinding("static", CHECK, "fail", None, message, metrics)


def check_buffer_contracts(modules: list[dict]) -> list[AdmissionFinding]:
    """Findings with status "fail", one per conflicting field; empty when the graph is consistent."""
    out: list[AdmissionFinding] = []
    producer: dict[str, dict] = {}
    for m in modules:
        for b in m.get("outputs", ()):
            if b in producer:
                out.append(_fail(f"shared buffer '{b}' has two producers: {producer[b]['name']} and {m['name']}", buffer=b))
            producer.setdefault(b, m)
    for c in modules:
        for b in c.get("inputs", ()):
            p = producer.get(b)
            if p is None:
                out.append(_fail(f"shared buffer '{b}' read by {c['name']} has no producer", buffer=b))
                continue
            need, give = c.get("contracts", {}).get(b), p.get("contracts", {}).get(b)
            if need is None:
                continue
            if give is None:
                out.append(_fail(f"shared buffer '{b}': {c['name']} states requirements, {p['name']} declares no contract",
                                 buffer=b))
                continue
            superset = need.get("accepts_superset_rcut") is True and give.get("superset_allowed") is True
            more_atoms = need.get("accepts_superset_atoms") is True and give.get("superset_allowed") is True
            for key, want in need.items():
                if key in ("accepts_superset_rcut", "accepts_superset_atoms", "reduce_weight", "reduce_weight_parameter"):
                    continue
                if key not in give:
                    out.append(_fail(f"shared buffer '{b}': {c['name']} requires {key} = {want}, {p['name']} does not "
                                     f"state {key}", buffer=b, field=key, required=want))
                elif superset and key == "rcut_nm" and give[key] >= want:
                    continue
                elif more_atoms and key == "atoms" and _covers(give[key], want):
                    continue
                elif not _same(give[key], want):
                    out.append(_fail(f"shared buffer '{b}': {c['name']} requires {key} = {want}, {p['name']} gives "
                                     f"{give[key]}", buffer=b, field=key, required=want, given=give[key]))
    for b, p in producer.items():
        if p.get("contracts", {}).get(b, {}).get("reduce") != "once":
            continue
        n = 0
        for c in modules:
            con = c.get("contracts", {}).get(b, {})
            if b not in c.get("inputs", ()) or con.get("reduce") != "once":
                continue
            drives = not c.get("observe_only", False)
            n += drives or bool(p.get("observe_only", False))
            got = (con.get("reduce_weight", 1.0), con.get("reduce_weight_parameter", ""))
            want = (p.get("weight", 1.0), p.get("weight_parameter", "")) if drives else (1.0, "")
            if got != want:
                out.append(_fail(f"shared buffer '{b}': {c['name']} reduces it with weight {got}, " +
                                 (f"{p['name']} has weight {want}" if drives else f"an observe-only reduction needs {want}"),
                                 buffer=b, field="reduce_weight", required=want, given=got))
            if drives and (c.get("weight", 1.0), c.get("weight_parameter", "")) != (1.0, ""):
                out.append(_fail(f"{c['name']} reduces shared buffer '{b}' into forces and has a weight of its own: weight the "
                                 f"producers instead", buffer=b, field="weight"))
        if n != 1:
            out.append(_fail(f"shared buffer '{b}' of {p['name']} must be reduced into forces exactly once, it is reduced "
                             f"by {n} modules", buffer=b, field="reduce", required=1, given=n))
    return out
