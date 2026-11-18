"""JAX backend (M4): differentiable second execution path.

Same pairwise semantics as the NumPy kernels (explicit per-pair sums,
min-image under PBC, F = -grad U, linear lambda mixtures), expressed with
jax.numpy so that jax.grad gives dU/dq and dU/dlambda without hand
derivatives. float64 is forced (semantics.md §2): the config update happens
at import of this module; creating arrays before that would lock float32.

Cross-backend parity (vs NumPy reference) is checked in
tests/cross_backend/test_jax_parity.py under tolerance_policies/m4_parity_v1.

JIT: evaluate_jit is opt-in per system shape (compile cache keyed by
(n_particles, n_pairs_per_term, backend version) — construction plan §8.1
cache-key rule; the key is recorded, not yet persisted).
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.backends.numpy_ref.report import EnergyReport, TermResult
from hamiltonianir.errors import EvaluationError, UnsupportedFeatureError
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.operators import get_operator
from hamiltonianir.operators.coulomb import COULOMB_K_KJNM_PER_MOL_E2

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except ImportError as _exc:  # pragma: no cover - env-dependent
    raise ImportError("JAX backend requires the jax package") from _exc

__all__ = ["JAXBackend", "check_capability"]

SUPPORTED_OPERATORS = frozenset({"harmonic_bond", "lennard_jones",
                                 "coulomb_direct"})


def check_capability(system: PhysicalSystem) -> None:
    problems = []
    sem = system.semantics
    if sem.periodicity not in ("vacuum", "orthorhombic_min_image"):
        problems.append(f"periodicity={sem.periodicity!r}")
    if sem.cutoff_policy != "none":
        problems.append(f"cutoff_policy={sem.cutoff_policy!r}")
    if system.boundary.mode == "periodic" and system.boundary.box_nm is None:
        problems.append("periodic boundary without box")
    for term in system.terms:
        if term.operator not in SUPPORTED_OPERATORS:
            problems.append(f"term {term.name!r}: operator "
                            f"{term.operator!r} not supported")
        elif term.selection.kind not in get_operator(
                term.operator).allowed_selections:
            problems.append(f"term {term.name!r}: selection kind "
                            f"{term.selection.kind!r} not supported")
    if problems:
        raise UnsupportedFeatureError(
            "JAX backend capability mismatch: " + "; ".join(problems),
            code="HI-CAP-004", context={"problems": problems})


class JAXBackend:
    backend_name = "jax"

    def __init__(self, system: PhysicalSystem, device: str | None = None):
        check_capability(system)
        self.system = system
        self.device = None
        if device is not None:
            try:
                match = [d for d in jax.devices() if str(d) == device]
            except Exception as exc:  # pragma: no cover
                raise UnsupportedFeatureError(
                    f"cannot enumerate jax devices: {exc}",
                    code="HI-CAP-005") from exc
            if not match:
                raise UnsupportedFeatureError(
                    f"jax device {device!r} not present; available: "
                    f"{[str(d) for d in jax.devices()]}",
                    code="HI-CAP-005")
            self.device = match[0]
        self._box = (np.asarray(system.boundary.box_nm, dtype=np.float64)
                     if system.boundary.mode == "periodic" else None)
        self._terms = [get_operator(t.operator).bind_term(t, system)
                       for t in system.terms]
        # static pair-index arrays per (term, endpoint variant)
        self._static: list[dict] = []
        for bound in self._terms:
            ii = np.array([i for i, _ in bound.pairs], dtype=np.int32)
            jj = np.array([j for _, j in bound.pairs], dtype=np.int32)
            variants = ([("plain", bound.params)] if bound.lambda_name is None
                        else [("lambda_a", bound.params_a),
                              ("lambda_b", bound.params_b)])
            entry = {"bound": bound, "ii": ii, "jj": jj, "variants": []}
            for kind, params in variants:
                if bound.operator == "coulomb_direct":
                    vec = {"qq": (self._charges_np()[ii]
                                  * self._charges_np()[jj])}
                    entry["variants"].append((kind, vec, None))
                else:
                    entry["variants"].append((kind, params, None))
            self._static.append(entry)

    def _charges_np(self) -> np.ndarray:
        return np.asarray(self.system.particles.charges_e, dtype=np.float64)

    # --- kernels (mirror numpy_ref/kernels.py pairwise semantics) --------

    def _pair_geometry(self, positions, ii, jj):
        d = positions[jj] - positions[ii]
        if self._box is not None:
            d = d - self._box * jnp.round(d / self._box)
        r = jnp.linalg.norm(d, axis=1)
        return d, r, ii, jj

    def _energy_forces(self, positions, operator, ii, jj, params, qq=None):
        d, r, i_idx, j_idx = self._pair_geometry(positions, ii, jj)
        if operator == "harmonic_bond":
            dr = r - params["r0"]
            e_terms = params["k"] * dr * dr
            u_ij = d / r[:, None]
            dudr = 2.0 * params["k"] * dr
        elif operator == "lennard_jones":
            s6 = (params["sigma"] / r) ** 6
            s12 = s6 * s6
            e_terms = 4.0 * params["epsilon"] * (s12 - s6)
            u_ij = d / r[:, None]
            dudr = 24.0 * params["epsilon"] * (-2.0 * s12 + s6) / r
        elif operator == "coulomb_direct":
            e_terms = COULOMB_K_KJNM_PER_MOL_E2 * qq / r
            u_ij = d / r[:, None]
            dudr = -COULOMB_K_KJNM_PER_MOL_E2 * qq / (r * r)
        else:
            raise AssertionError(operator)
        energy = jnp.sum(e_terms)
        # forces via explicit autograd on the scatter-free form:
        # F_i = +dudr * u_ij  (pair contribution), accumulated below.
        f_pair_i = dudr[:, None] * u_ij
        n = positions.shape[0]
        fi = jnp.zeros((n, 3), dtype=positions.dtype) \
            .at[i_idx].add(f_pair_i)
        fi = fi.at[j_idx].add(-f_pair_i)
        return energy, fi

    def _term_energies_forces(self, positions, entry, params, qq=None):
        return self._energy_forces(positions, entry["bound"].operator,
                                   entry["ii"], entry["jj"], params, qq=qq)

    # --- public API -------------------------------------------------------

    def evaluate(self, positions, lambdas: dict[str, float] | None = None,
                 jit: bool = False) -> EnergyReport:
        positions = np.asarray(positions, dtype=np.float64)
        n = len(self.system.particles)
        if positions.shape != (n, 3) or not np.all(np.isfinite(positions)):
            raise EvaluationError(
                f"positions must be finite with shape ({n}, 3)",
                code="HI-EVL-001")
        lambdas = dict(lambdas) if lambdas else {}
        pos = jnp.asarray(positions)
        if self.device is not None:
            pos = jax.device_put(pos, self.device)

        results: list[TermResult] = []
        total_energy = 0.0
        total_forces = np.zeros_like(positions)
        for entry in self._static:  # declaration order
            bound = entry["bound"]
            if bound.lambda_name is None:
                kind, params, _ = entry["variants"][0]
                qq = params.get("qq") if kind == "plain" and \
                    bound.operator == "coulomb_direct" else None
                energy, forces = self._term_energies_forces(
                    pos, entry, params, qq=qq)
                results.append(TermResult(bound.term_name, bound.operator,
                                          float(energy),
                                          np.asarray(forces)))
            else:
                name = bound.lambda_name
                if name not in lambdas:
                    from hamiltonianir.errors import SemanticsError
                    raise SemanticsError(
                        f"lambda {name!r} has no value", code="HI-SEM-003")
                t = float(lambdas[name])
                lp = self.system.lambda_parameters[name]
                if not lp.contains(t):
                    from hamiltonianir.errors import SemanticsError
                    raise SemanticsError(
                        f"lambda {name!r} = {t} outside [{lp.lower}, "
                        f"{lp.upper}]", code="HI-SEM-003")
                params = {k: v for k, v in entry["variants"][0][1].items()}
                params_b = {k: v for k, v in entry["variants"][1][1].items()}
                ua, fa = self._term_energies_forces(pos, entry, params)
                ub, fb = self._term_energies_forces(pos, entry, params_b)
                energy = (1.0 - t) * ua + t * ub
                forces = (1.0 - t) * fa + t * fb
                results.append(TermResult(
                    bound.term_name, bound.operator, float(energy),
                    np.asarray(forces), lambda_name=name,
                    dudlambda=float(ub - ua)))
            total_energy = total_energy + results[-1].energy
            total_forces = total_forces + results[-1].forces
        return EnergyReport(terms=tuple(results), total_energy=total_energy,
                            forces=total_forces, lambdas=lambdas)

    def total_energy_jit(self, positions, lambdas: dict[str, float],
                         cache=None) -> float:
        """JIT-compiled total energy at fixed lambda values. Uses the
        persistent compile cache (plan §8.1 key); compile is keyed by
        IR fingerprint + backend version + environment + shapes, NOT by
        lambda values (lambda enters as a traced argument)."""
        from hamiltonianir.backends.jax.cache import JAXCompileCache
        cache = cache or JAXCompileCache()
        fn, _meta = cache.get_or_compile(self.system, self)
        pos = jnp.asarray(positions, dtype=np.float64)
        names = sorted(self.system.lambda_parameters)
        if names:
            tvec = jnp.asarray([self._validated_lambda(n, lambdas)
                                for n in names], dtype=jnp.float64)
        else:
            tvec = jnp.zeros((0,), dtype=jnp.float64)
        return float(fn(pos, tvec))

    def evaluate_jit(self, positions, lambdas: dict[str, float],
                     cache=None) -> EnergyReport:
        """JIT-compiled aggregate evaluation: total energy plus forces via
        autograd on the compiled graph (F = -grad, validated in M4 tests).
        Per-term decomposition is NOT produced on this path."""
        from hamiltonianir.backends.jax.cache import JAXCompileCache
        cache = cache or JAXCompileCache()
        n = len(self.system.particles)
        if positions.shape != (n, 3) or not np.all(np.isfinite(positions)):
            raise EvaluationError(
                f"positions must be finite with shape ({n}, 3)",
                code="HI-EVL-001")
        fn, _meta = cache.get_or_compile(self.system, self)
        pos = jnp.asarray(positions, dtype=np.float64)
        names = sorted(self.system.lambda_parameters)
        if names:
            tvec = jnp.asarray([self._validated_lambda(n, lambdas)
                                for n in names], dtype=jnp.float64)
        else:
            tvec = jnp.zeros((0,), dtype=jnp.float64)
        energy, grad = jax.value_and_grad(fn)(pos, tvec)
        return EnergyReport(terms=(), total_energy=float(energy),
                            forces=-np.asarray(grad, dtype=np.float64),
                            lambdas=dict(lambdas))

    def _validated_lambda(self, name: str,
                          lambdas: dict[str, float]) -> float:
        from hamiltonianir.errors import SemanticsError
        if name not in lambdas:
            raise SemanticsError(f"lambda {name!r} has no value",
                                 code="HI-SEM-003")
        t = float(lambdas[name])
        lp = self.system.lambda_parameters[name]
        if not lp.contains(t):
            raise SemanticsError(
                f"lambda {name!r} = {t} outside [{lp.lower}, {lp.upper}]",
                code="HI-SEM-003")
        return t

    def _build_compiled_energy_fn(self, n_lambda: int):
        """Build (pos, tvec) -> total energy closure over this backend's
        static term table; lambda mixtures read their t from tvec in
        sorted-lambda-name order."""
        static = []
        lambda_names = sorted(self.system.lambda_parameters)
        for entry in self._static:
            bound = entry["bound"]
            if bound.lambda_name is None:
                params = entry["variants"][0][1]
                qq = params.get("qq") if bound.operator == "coulomb_direct" \
                    else None
                static.append((entry, params, qq, None))
            else:
                idx = lambda_names.index(bound.lambda_name)
                pa = entry["variants"][0][1]
                pb = entry["variants"][1][1]
                static.append((entry, pa, pb, (idx,)))

        def energy_fn(pos, tvec):
            total = jnp.float64(0.0)
            for entry, pa, pb, lam in static:
                is_coul = entry["bound"].operator == "coulomb_direct"
                if lam is None:
                    e, _ = self._term_energies_forces(
                        pos, entry, pa, qq=pa.get("qq") if is_coul else None)
                else:
                    # semantics.md: U(q,t) = (1-t) U_A(q) + t U_B(q) — mix
                    # endpoint ENERGIES, never parameters (energy is not
                    # linear in r0 / sigma / k*r0 ...)
                    t = tvec[lam[0]]
                    ua, _ = self._term_energies_forces(
                        pos, entry, pa, qq=pa.get("qq") if is_coul else None)
                    ub, _ = self._term_energies_forces(
                        pos, entry, pb, qq=pb.get("qq") if is_coul else None)
                    e = (1.0 - t) * ua + t * ub
                total = total + e
            return total

        return jax.jit(energy_fn)
