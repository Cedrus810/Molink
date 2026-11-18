from hamiltonianir.operators.base import EnergyOperator, ParamSpec


class LennardJonesOperator(EnergyOperator):
    name = "lennard_jones"
    param_contract = (
        ParamSpec("sigma", "nm", "LJ size parameter (zero-crossing distance)"),
        ParamSpec("epsilon", "kJ/mol", "LJ well depth"),
    )
    expression = "U = 4 epsilon [(sigma/r)^12 - (sigma/r)^6]"
    differentiability = "smooth for r > 0; singular as r -> 0"
    assumptions = (
        "single (sigma, epsilon) per term: no mixing rules in M0",
        "no cutoff: every selected pair is summed (min-image under PBC)",
        "repulsive divergence at r -> 0 raises HI-EVL-002 on overflow",
    )
    allowed_selections = frozenset({"all_pairs", "pair_list"})
