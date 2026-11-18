from hamiltonianir.operators.base import EnergyOperator, ParamSpec

# Coulomb constant in canonical units: CODATA-2018, the value OpenMM 8.5.2
# actually uses (measured 2026-11-16 from a two-charge Reference context;
# user decision 2026-11-16). Until then this project used 138.935456
# (relative difference 1.2e-8), see docs/semantics.md §1 and ADR-005.
COULOMB_K_KJNM_PER_MOL_E2 = 138.93545764438198


class CoulombDirectOperator(EnergyOperator):
    name = "coulomb_direct"
    param_contract = ()  # charges come from particles
    expression = "U = sum_pairs k_e q_i q_j / r"
    differentiability = "smooth for r > 0; singular as r -> 0"
    assumptions = (
        "direct pairwise sum with minimum image; NO lattice/PME summation",
        "no cutoff, no screening, no dielectric scaling",
        "k_e = 138.93545764438198 kJ nm / (mol e^2) (CODATA-2018, = OpenMM 8.5.2)",
    )
    allowed_selections = frozenset({"all_pairs", "pair_list"})
