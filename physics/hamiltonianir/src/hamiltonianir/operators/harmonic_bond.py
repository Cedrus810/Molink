from hamiltonianir.errors import SemanticsError  # noqa: F401 (re-export convenience)
from hamiltonianir.operators.base import EnergyOperator, ParamSpec


class HarmonicBondOperator(EnergyOperator):
    name = "harmonic_bond"
    param_contract = (
        ParamSpec("k", "kJ/mol/nm**2", "spring constant"),
        ParamSpec("r0", "nm", "equilibrium bond length"),
    )
    expression = "U = sum_bonds k (r - r0)^2"
    differentiability = "smooth"
    assumptions = (
        "r0 >= 0; k > 0 expected physically but not enforced",
    )
    allowed_selections = frozenset({"topology_bonds", "pair_list"})
