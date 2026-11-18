import pytest

from hamiltonianir.errors import DanglingReferenceError
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.hir.core import (
    difference_atoms,
    intersection_atoms,
    resolve_selection,
    union_atoms,
)


def make_system_doc(particle_order=("A", "B", "C"), mirrored_bond=False):
    particles = [
        {"id": pid, "species": "X", "mass": [10.0, "u"], "charge": [0.0, "e"]}
        for pid in particle_order
    ]
    bonds = [{"a": "C", "b": "A"}]
    if mirrored_bond:
        bonds.append({"a": "A", "b": "C"})
    return {
        "schema_version": "0.1",
        "name": "core_test",
        "particles": particles,
        "topology": {"bonds": bonds},
        "boundary": {"type": "vacuum"},
        "energy_terms": [
            {"name": "bonds", "operator": "harmonic_bond",
             "selection": {"kind": "topology_bonds"},
             "parameter_refs": ["k", "r0"]},
        ],
        "parameters": [
            {"name": "k", "value": [500.0, "kJ/mol/nm**2"]},
            {"name": "r0", "value": [0.2, "nm"]},
        ],
    }


def test_canonical_particle_order_is_sorted():
    doc = parse_doc(make_system_doc(particle_order=("C", "A", "B")))
    sysm = PhysicalSystem.from_doc(doc)
    assert sysm.particles.ids == ("A", "B", "C")


def test_index_lookup_and_unknown_id():
    sysm = PhysicalSystem.from_doc(parse_doc(make_system_doc()))
    assert sysm.particles.index("B") == 1
    with pytest.raises(DanglingReferenceError) as ei:
        sysm.particles.index("ZZZ")
    assert ei.value.code == "HI-REF-003"


def test_topology_normalizes_mirrored_duplicates():
    doc = parse_doc(make_system_doc(mirrored_bond=True))
    sysm = PhysicalSystem.from_doc(doc)
    assert sysm.topology.bonds == (("A", "C"),)


def test_topology_bonds_selection_resolves_indices():
    sysm = PhysicalSystem.from_doc(parse_doc(make_system_doc()))
    sel = sysm.terms[0].selection
    rs = resolve_selection(sel, sysm.particles, sysm.topology)
    assert rs.pairs == ((0, 2),)
    assert rs.atoms == (0, 2)


def _with_terms(raw: dict, *terms: dict):
    raw = dict(raw)
    raw["energy_terms"] = list(terms)
    return parse_doc(raw)


def test_all_pairs_with_symmetrized_exclusion():
    raw = make_system_doc()
    raw["parameters"] = [{"name": "s", "value": [0.3, "nm"]},
                         {"name": "e", "value": [0.1, "kJ/mol"]}]
    doc = _with_terms(
        raw,
        {"name": "lj", "operator": "lennard_jones",
         "selection": {"kind": "all_pairs",
                       "exclude": [["C", "A"], ["A", "B"]]},
         "parameter_refs": ["s", "e"]},
    )
    sysm = PhysicalSystem.from_doc(doc)
    rs = sysm.resolve(sysm.terms[0])
    assert rs.pairs == ((1, 2),)  # (0,2) and (0,1) excluded, order-insensitive


def test_pair_list_and_atom_list_selection():
    base = make_system_doc()
    doc = _with_terms(
        base,
        {"name": "pairs", "operator": "harmonic_bond",
         "selection": {"kind": "pair_list", "pairs": [["B", "A"], ["A", "C"]]},
         "parameter_refs": ["k", "r0"]},
        {"name": "atoms", "operator": "harmonic_bond",
         "selection": {"kind": "atom_list", "atoms": ["C", "A", "C"]},
         "parameter_refs": ["k", "r0"]},
    )
    sysm = PhysicalSystem.from_doc(doc)
    assert sysm.resolve(sysm.terms[0]).pairs == ((0, 1), (0, 2))
    assert sysm.resolve(sysm.terms[1]).atoms == (0, 2)


def test_boundary_box_converted_to_canonical_nm():
    raw = make_system_doc()
    raw["boundary"] = {"type": "periodic",
                       "box_lengths": [[20.0, "angstrom"], [1.5, "nm"],
                                       [1.5, "nm"]]}
    raw["semantics"] = {"periodicity": "orthorhombic_min_image"}
    sysm = PhysicalSystem.from_doc(parse_doc(raw))
    assert sysm.boundary.mode == "periodic"
    assert sysm.boundary.box_nm == pytest.approx((2.0, 1.5, 1.5))


def test_particle_quantities_converted_to_canonical():
    raw = make_system_doc()
    raw["particles"][0] = {"id": "A", "species": "X",
                           "mass": [10.0, "dalton"],
                           "charge": [0.5, "elementary_charge"]}
    sysm = PhysicalSystem.from_doc(parse_doc(raw))
    assert sysm.particles.masses_u[0] == pytest.approx(10.0)
    assert sysm.particles.charges_e[0] == pytest.approx(0.5)


def test_atom_set_algebra():
    doc = _with_terms(
        make_system_doc(),
        {"name": "sel_a", "operator": "harmonic_bond",
         "selection": {"kind": "atom_list", "atoms": ["A", "B"]},
         "parameter_refs": ["k", "r0"]},
        {"name": "sel_b", "operator": "harmonic_bond",
         "selection": {"kind": "atom_list", "atoms": ["B", "C"]},
         "parameter_refs": ["k", "r0"]},
    )
    sysm = PhysicalSystem.from_doc(doc)
    a, b = (sysm.resolve(t) for t in doc.energy_terms)
    assert union_atoms(a, b) == (0, 1, 2)
    assert intersection_atoms(a, b) == (1,)
    assert difference_atoms(a, b) == (0,)
    assert difference_atoms(a, a) == ()
