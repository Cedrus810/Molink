# HamiltonianIR Semantics — M0 Scope

> This document is the contract for what "the same physical model" means in
> M0, the canonical unit policy, and the stable error codes. Implementation
> behavior that contradicts this document is a bug.
>
> Scope locked by construction plan decision D9; extensions require an ADR
> in `docs/adr/`.

## 1. Supported physics (M0)

| Category | Supported | Explicitly NOT supported (must error, never silently approximate) |
|---|---|---|
| Bonded terms | harmonic bond `U = k (r - r0)^2` | angles, dihedrals, constraints (SHAKE/RATTLE), Urey–Bradley |
| Non-bonded | Lennard-Jones `U = 4ε[(σ/r)^12 − (σ/r)^6]`, direct pairwise Coulomb `U = k_e q_i q_j / r` | cutoffs, switching/shifting, PME/Ewald, reaction field, dispersion correction, mixing rules (one LJ type per term), 1–2/1–3/1–4 auto-exclusions |
| Lambda | linear interpolation `U(λ) = (1−λ)U_A + λU_B`, λ ∈ [0, 1], per-term endpoint parameter sets | softcore, charge annihilation/decoupling protocols, nonlinear schedules, λ-dependent topology |
| Boundary | vacuum; orthorhombic box with componentwise minimum image | triclinic cells, arbitrary box matrices, image replication |
| Exclusions | explicit declared pair lists (symmetrized, deduplicated) | every implicit exclusion rule |

Semantics of "direct pairwise": every selected unordered pair {i, j} is
counted exactly once, with the minimum-image displacement in PBC. Image
copies are NOT separately summed (no lattice summation). This is a
deliberate M0 simplification, adequate for dilute boxes; it is recorded so
that no one mistakes it for a proper periodic sum.

Coulomb constant: `k_e = 138.93545764438198 kJ·nm/(mol·e²)` (CODATA-2018),
the value OpenMM 8.5.2 actually uses (measured 2026-11-16). Changed on
2026-11-16 by user decision ("这个一定要改") from 138.935456, which differed
from OpenMM by a relative 1.2e-8; earlier M1 parity never exposed this
because the OpenMM adapter passed the project constant into CustomBondForce.

## 2. Canonical units and float policy

| Kind | Canonical unit | pint comparison expression |
|---|---|---|
| length | nm | nanometer |
| energy | kJ/mol | kJ/mol |
| charge | e (elementary charge) | elementary_charge |
| mass | u (dalton) | dalton |
| time | ps | picosecond |
| temperature | K | kelvin |

- Input documents may use other units (e.g. angstrom, kcal/mol, amu); they
  are converted at load/binding time. Dimensional mismatches are hard errors.
- All arithmetic is float64 in canonical units. No mixed precision in M0.
- `F = -∇_q U` defines forces (kJ/mol/nm). Positions are (N, 3) float64
  arrays in nm; row i corresponds to particle i (see ordering, §4).

### 2a. Backend precision declaration (2026-11-02)

The model and the NumPy reference are float64. Each backend instance
declares the precision it actually evaluates in (`precision_policy`), and
is compared only under the tolerance policy of that declaration:

| policy | backends | compared with |
|---|---|---|
| `float64` | numpy_ref, JAX (x64), OpenMM Reference / CPU | `m1_parity_v1` / `m4_parity_v1` (1e-10 / 1e-9) |
| `mixed` | OpenMM CUDA / OpenCL (`Precision=mixed`: fp32 compute, fp64 only at the final step) | `m1_parity_mixed_v1` |

A mixed backend is never compared under the float64 contract; a platform
with no declared policy is refused (HI-CAP-003).

Refinement (2026-11-16, ADR-005, measured on S4): OpenMM's **CPU** platform
evaluates its *native* NonbondedForce below float64 (relative energy 5.6e-7,
force 1.9e-5 vs the reference) while its native bonded forces stay at
~1e-15. An OpenMM CPU backend that contains `nonbonded_lb_nocutoff`
therefore declares `mixed`. `m1_parity_mixed_v1` was calibrated on systems
of at most 16 particles and does **not** cover S4-sized systems (GPU mixed
bond forces reached 2.1e-4 there); a large-system mixed policy is pending.

### 2b. Imported host systems (schema v0.2, ADR-005)

Schema `0.2` (backward compatible: every 0.1 document stays valid) adds
per-particle `lj_sigma` / `lj_epsilon` and per-entry parameter **tables**
for four operators that reproduce OpenMM's expressions verbatim:

| operator | selection | scalar params | table columns (canonical units) | expression |
|---|---|---|---|---|
| `harmonic_bond_table` | `table_entries` | — | k (kJ/mol/nm²), r0 (nm) | Σ ½ k (r − r0)² |
| `harmonic_angle_table` | `table_entries` | — | k (kJ/mol/rad²), theta0 (rad) | Σ ½ k (θ − θ0)², vertex = 2nd particle |
| `periodic_torsion_table` | `table_entries` | — | periodicity (integer ≥ 1), phase (rad), k (kJ/mol) | Σ k [1 + cos(n φ − φ0)], IUPAC φ |
| `nonbonded_lb_nocutoff` | `all_pairs` (no exclude) | coulomb_constant (kJ nm/mol/e²) | charge_product (e²), sigma (nm), epsilon (kJ/mol) per exception | Lorentz–Berthelot LJ + k_e q_i q_j / r over non-exception pairs, plus each exception's own LJ + Coulomb |

- The ½ factors are part of the table operators. The M0 `harmonic_bond`
  stays `k (r − r0)²`; the two are different operators.
- The Coulomb constant is **declared** on the nonbonded term: an imported
  model keeps its engine's value (OpenMM 8.5.2: 138.93545764438198, equal to
  the project constant since 2026-11-16). The OpenMM backend refuses
  (HI-CAP-003) a declared constant different from its own build's.
- Table operators carry no λ (HI-CAP-002) and require a vacuum boundary
  (HI-CAP-001). The JAX backend refuses them (HI-CAP-004).
- Importer: `hamiltonianir.importers.openmm_system` accepts
  HarmonicBond/HarmonicAngle/PeriodicTorsion/NoCutoff NonbondedForce,
  ignores CMMotionRemover, reports constraints, and refuses anything else
  (other forces, periodic systems, virtual sites, parameter offsets) with
  HI-CAP-001.

## 3. Lambda semantics

- A `lambda_parameter` names a scalar λ with locked endpoints 0 and 1.
- A term with `lambda_scaling` evaluates as
  `U(λ) = (1−λ)·U(params_A) + λ·U(params_B)`, hence
  `dU/dλ = U(params_B) − U(params_A)` (constant in q) and forces are
  `F(λ) = (1−λ)·F_A + λ·F_B`.
- λ values outside [0, 1] are rejected (`HI-SEM-003`).

## 4. Ordering and canonicalization

- Particle index = position in the canonical particle order, which is
  **sorted by particle id**. Any input ordering is normalized at load;
  positions arrays must follow the canonical order (`hamir inspect` shows it).
- Exclusion/pair lists are internally sorted per-pair and deduplicated.
- Energy terms and parameters are canonicalized (sorted by name) for
  serialization and content hashing; evaluation order = declaration order.

## 5. Error codes (stable contract)

| Code | Class | Meaning |
|---|---|---|
| HI-SCH-001 | SchemaError | structural schema validation failed (pydantic) |
| HI-SCH-002 | SchemaError | unsupported schema_version |
| HI-SCH-003 | SchemaError | system declares no particles |
| HI-UNT-001 | UnitError | unit dimension mismatch / inconvertible units |
| HI-UNT-002 | UnitError | unparseable unit string |
| HI-REF-001 | DanglingReferenceError | term references unknown parameter |
| HI-REF-002 | DanglingReferenceError | duplicate particle id |
| HI-REF-003 | DanglingReferenceError | reference to unknown particle id |
| HI-REF-004 | DanglingReferenceError | self-pair (a == b) |
| HI-REF-005 | DanglingReferenceError | duplicate parameter name |
| HI-REF-006 | DanglingReferenceError | duplicate energy term name |
| HI-REF-007 | DanglingReferenceError | term references unknown lambda parameter |
| HI-SEM-001 | SemanticsError | conflicting or incomplete semantic declaration |
| HI-SEM-002 | SemanticsError | non-positive box length |
| HI-SEM-003 | SemanticsError | lambda value outside [0, 1] |
| HI-CAP-001 | UnsupportedFeatureError | operator/feature outside M0 set |
| HI-CAP-002 | UnsupportedFeatureError | lambda endpoints other than [0, 1] |
| HI-CAP-003 | UnsupportedFeatureError | OpenMM backend capability mismatch (incl. a platform with no declared precision policy, §2a) |
| HI-CAP-004 | UnsupportedFeatureError | JAX backend capability mismatch |
| HI-CAP-005 | UnsupportedFeatureError | multi-device placement requested (interface-only; partitioning needs the M5 error model) |
| HI-EVL-001 | EvaluationError | bad positions (shape/finiteness) at evaluate() |
| HI-EVL-002 | EvaluationError | non-finite energy, dU/dr or forces in a kernel or after accumulation (r -> 0 singularity, overflow) |
| HI-PLG-001 | PluginAdmissionError | plugin declaration failed schema validation / malformed entry_point / duplicate contract names |
| HI-PLG-002 | PluginAdmissionError | plugin lambda_namespace references an unknown lambda parameter |
| HI-PLG-003 | PluginAdmissionError | energy-channel double-counting conflict: electrostatics claim overlapping coulomb terms not fully covered by displaces_terms, or displacement target does not exist; a module swapped in for an existing force without declaring that it replaces it (`check_replacement`, 2026-12-22) |
| HI-PLG-004 | PluginAdmissionError | black-box behavioral check failed (determinism, finiteness, F=-grad U residual, translation invariance) |
| HI-PLG-005 | PluginAdmissionError | entry point not loadable / not callable / contract violation at call (malformed return, wrong shapes) |
| HI-PLG-006 | PluginAdmissionError | declaration internally inconsistent or requests features outside admission v0.1 (dU/dlambda contract, external state, parameter binding mismatch); at evaluation: two plugins displacing the same term |
| HI-PLG-007 | PluginAdmissionError | evaluation requested with a plugin whose admission is absent, rejected, or stale (system or declaration hash changed after admission); registry (ADR-007): plugin not registered, or a blocking identity field changed since registration |
| HI-PLG-008 | PluginAdmissionError | registry (ADR-007): the plugin was retired; it runs again only after a new admission + registration |

Codes are append-only. Adding a code requires updating this table in the
same change.

## 6. Reports

Validation/evidence reports embed: `physical_ir_hash` (content hash of the
normalized IR), `backend`, `backend_version`, `environment_id` (fingerprint
of interpreter + package versions), `precision_policy` ("float64" in M0),
and one entry per rule with `applicable`, `status`, `metrics`,
`tolerance_policy_id`, and a `reproducer` path on failure. Reports contain
no timestamps: identical environment + inputs produce byte-identical
reports.

## 7. Plugin admission (v0.1, ADR-004)

A plugin is admitted by declaration (`PluginDoc`, frozen pydantic), never
by inference from code. The pipeline is declaration -> static checks (no
plugin code executed) -> black-box oracle -> verdict. Rejection is
first-class: any failed check yields a machine-readable report with a
stable HI-PLG code — never a silent fallback or partial admission.

Callable contract (fixed): `fn(positions, box, params, lambdas)` where
`positions` contains ONLY the declared selection's rows (canonical order,
nm), `box` is None or (3,) lengths in nm, `params` maps contract names to
floats in canonical units, `lambdas` maps the declared namespace to
floats. Return: float, or (float, forces) with forces (n, 3).

Hard gates in v0.1: translation invariance (no absolute lab-frame
anchoring), bitwise determinism, finite outputs, and — when analytic
forces are declared — scaled FD residual under
`tolerance_policies/plugin_oracle_v1.json`. The "electrostatic coupling
is computed exactly once" rule is enforced statically: an
`energy_channel="electrostatics"` declaration overlapping existing
coulomb terms must displace ALL of them (`displaces_terms`).

Not admitted in v0.1 (must error, HI-PLG-006): dU/dlambda contracts,
externally accumulated state. The oracle executes the callable in-process;
isolation is future work, not a claimed safety boundary.

### 7a. Evaluation integration (numpy reference, 2026-11-10)

Design note (2026-11-13): [PROJECT_DESIGN.md](PROJECT_DESIGN.md) describes
future separation of sampling, target/reweighting, and observable outputs.
The current API remains as specified below: `dynamics` and `reweighting`
both enter the evaluation totals. No integrator consumes them in this
repository; runtime integration needs an explicit consumption contract.

`evaluate_with_plugins(system_doc, positions, plugins, lambdas=...)`
evaluates admitted plugins as energy terms alongside the system's native
terms:

- Admission validity is re-checked at evaluation: the report must be
  `admitted`, and BOTH hashes (declaration, system) must match the
  current objects — otherwise HI-PLG-007. A plugin admitted against a
  system that has since changed is never evaluated.
- `displaces_terms` are REPLACED, not added to: displaced native terms
  are excluded from the evaluation entirely. Two plugins displacing the
  same term is a conflict (HI-PLG-006).
- `role_in_hamiltonian="observable"` plugin terms are evaluated and
  reported per-term, but excluded from `total_energy` and total forces
  (they are observables, not parts of H). `dynamics` and `reweighting`
  terms enter the totals. This is the per-item role field of the
  design discussion: whether a term drives the dynamics is declared per
  term, never assumed globally.
- Accumulation order (fixed): native terms in declaration order, then
  plugin terms sorted by plugin name. Plugin forces are scattered into
  the (N, 3) array at the declared selection's canonical-order rows.
- Plugin parameters are re-bound through the declared contract at
  evaluation (canonical conversion, same as admission). Plugin callable
  exceptions surface as HI-PLG-005, not as raw exceptions.

### 7b. Observable record plugins (schema 0.2, ADR-006, 2026-11-18)

`kind="observable_record"` (`ObservablePluginDoc`, `schema_version "0.2"`)
declares a multi-field per-frame record that is never part of H. The
v0.1 `PluginDoc` (`energy_term`, `"0.1"`) is unchanged; `parse_declaration`
dispatches on `kind`.

- Declaration: `name`, `entry_point`, `selection_atoms`, `param_contract`
  as in §7; `outputs` = ordered `{name, kind, unit?, nullable?}` with
  `kind ∈ {quantity, count, flag, text}` — only `quantity` carries a unit;
  optional `config` (JSON object). No force / differentiability / energy
  channel / displacement / λ fields (extra=forbid); the role is fixed to
  `observable`. Violations: HI-PLG-001.
- Callable contract: `entry_point` names a factory `build(config) -> fn`;
  `fn(positions, box, params, lambdas) -> dict` with exactly the declared
  output names; value types per kind (numpy scalars accepted), `None` only
  where `nullable`. Malformed output, a failing factory or an exception in
  the call: HI-PLG-005.
- Static checks: selection (HI-REF-003), name (HI-REF-006), parameter
  units and binding as §7, `quantity` units parse (HI-UNT-002). When the
  caller supplies the MOLINK manifest's `outputs.records.fields`
  (`admit_plugin(..., molink_fields=, runtime_columns=)`), the declared
  outputs minus `runtime_columns` must match it by name (HI-PLG-006) and
  unit — `quantity`: same dimension and a 1:1 conversion; `count`: `"1"`;
  `flag`: `"bool"` (HI-UNT-001). Without manifest fields the check is
  `not_applicable`.
- Oracle: finiteness of `quantity` fields, bitwise determinism of every
  field on a repeated call, and translation invariance of every
  `quantity` field under the §7 gate (`plugin_oracle_v1`
  `translation_rel_tol`, relative to `max(|x|, 1)` in the declared unit)
  — HI-PLG-004.
- Evaluation: an `observable_record` passed to `evaluate_with_plugins`
  is refused (HI-PLG-006); the runtime (MOLINK observer) executes it.
- No new error codes.

### 7c. Registry and retirement (ADR-007, 2026-11-18)

`hamiltonianir.plugins.register / check / retire` keep one directory per
plugin: `<registry>/<name>/entry.json` (status `admitted` | `retired`,
declaration, identity, admission report) and an append-only
`history.jsonl` (admitted, superseded, retired; nothing is deleted).

- `register` accepts only an `admitted` report of the same plugin
  (otherwise HI-PLG-007); an existing entry of that name is moved into
  history as `superseded`.
- Identity is compared field by field, never by hash. **Blocking**
  (`check` fails with HI-PLG-007 and names every differing field): the
  declaration without `config`; `config` values, where a string naming an
  existing file is recorded as `{path, size}`; the system's name, particle
  count, boundary type and per-term (name, operator, selection kind,
  entry count); the tolerance policy id. **Recorded** (returned as
  warnings, the run proceeds): config file mtimes, the entry module's
  file (path, size, mtime), and package versions (python, numpy, jax,
  jaxlib, openmm, pydantic, pint). A same-size content change of a config
  file is not detected (no hashes, no copies; ADR-007 "不做").
- `retire` marks the entry `retired` and keeps it; `check` then fails
  with HI-PLG-008. Coming back = re-admission + `register`.
- Registry files carry timestamps (they are a history); admission reports
  still do not (§6).

### 7d. Force-provider modules (schema 0.3, ADR-008, 2026-12-07)

- `kind: force_provider`, `schema_version: "0.3"`: a force module the MOLINK
  runtime attaches to an OpenMM System. Required: `entry_point` (evaluator
  factory), `builder` (= the MOLINK manifest's `adapter.options.builder`),
  `energy_unit` kJ/mol, `force_unit` kJ/mol/nm, `position_unit` nm,
  `periodic`, `precision` (double | mixed | single), `role_in_hamiltonian`,
  `energy_channel`, `energy_zero` (interaction_only |
  includes_reference_energies | arbitrary; declared, not verified);
  optional `displaces_terms` (empty = additive), `energy_zero_note`,
  `config`. Violations: HI-PLG-001.
- Factory contract: `build(config) -> fn(positions (N,3) nm, box (3,3) nm |
  None) -> (energy kJ/mol, forces (N,3) kJ/mol/nm)` of the module ALONE over
  the whole system. Call failures / wrong shapes: HI-PLG-005.
- Static: name free (HI-REF-006); `periodic` matches the system boundary
  (HI-SEM-001); displaced terms exist and electrostatics is computed once
  (HI-PLG-003); with the MOLINK manifest: kind, adapter and builder
  (HI-PLG-006), units and `force_semantics: conservative_gradient`
  (HI-UNT-001).
- Oracle (HI-PLG-004): determinism, finiteness, F = -grad U by five-point
  FD, translation invariance, minimum-image invariance (periodic). Policy by
  `precision`: double -> `plugin_oracle_v1` (bitwise determinism);
  mixed/single -> `force_provider_gpu_v4`（2026-12-16：v3 + 与能量常数无关的三项能量检查，限值 = FD 阈值；v3 被取代） (bounded repeat spread, fixed FD
  step on a deterministic atom subset; limits from measurement on two
  models and two GPUs; v1, v2 superseded 2026-12-07). A policy
  check without a calibrated limit fails.
- `admit_force_provider(decl, system, positions, box=, molink_manifest=)`;
  `admit_plugin` refuses force_provider declarations (HI-PLG-006), and so
  does `evaluate_with_plugins` (the runtime evaluates them inside OpenMM).
  Registry (§7c) unchanged; its policy id follows `precision`.
- OpenMM import: a periodic System is imported only without energy terms
  (forces ignored or an all-zero NonbondedForce, orthorhombic box);
  `periodic=True` declares a force-free System periodic. Otherwise
  HI-CAP-001 as before.
