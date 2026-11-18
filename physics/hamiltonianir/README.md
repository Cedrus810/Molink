# HamiltonianIR

[English](README.md) | [简体中文](README.zh.md)

A physical-semantics compilation and validation framework for composing
heterogeneous molecular simulation algorithms.

Algorithms enter with explicit physical declarations: what they compute,
which interactions they cover or replace, and how their outputs are used.
The long-term design connects these contracts to compilation, validation,
replacement, and revalidation after changes. The current software is a
prototype for physical composition and validation.

- [Overall design and next gates](docs/PROJECT_DESIGN.md) — current design baseline (v0.2, 2026-11-13).
- [Implemented architecture](docs/architecture.md).
- [Executable semantics, canonical units, error codes](docs/semantics.md).
- [Construction plan and implementation log](docs/CONSTRUCTION_PLAN.md).
- [Preprint draft and text](docs/PREPRINT_DRAFT_2026-11-10.md), [preprint text](docs/PREPRINT_TEXT_2026-11-10.md) — 2026-11-10 working draft.
- [Prior-art audit](docs/PRIOR_ART_AUDIT_2026-11-02.md).
- [Original research plan](docs/RESEARCH_AND_IMPLEMENTATION_PLAN.md) — historical v0.1.

Status: **M0–M4 implemented** (NumPy reference interpreter, OpenMM and JAX
backends, validation engine, MIR passes), with the 2026-10-26 acceptance
defects A1–A9 fixed. **Initial plugin admission and evaluation P1/P2 are
implemented**: declarations, static and behavioral checks, native-term
replacement, and evaluation on the NumPy reference only.
Supported physics is deliberately minimal — harmonic bond, Lennard-Jones (no
cutoff), direct Coulomb (no PME), linear lambda interpolation, vacuum /
orthorhombic minimum-image PBC. The model and the reference are float64;
OpenMM GPU platforms run under a declared mixed-precision policy
(`docs/semantics.md` §2a).

Plugins do not yet execute through OpenMM/JAX. The MOLINK boundary is an
experimental contract with a mock consumer; its final division of
responsibilities remains open. Integrators, trajectories, general plugin
lifecycle management, and complete implementation/weight/dependency
invalidation are future work. Current evaluation excludes `observable`
terms from totals but includes both `dynamics` and `reweighting`; a real
dynamics integration needs separate sampling and reweighting outputs.

The full test suite last recorded **219 passed** (2026-11-10 evidence-rebuild
record; the 2026-11-13 documentation sweep additionally re-ran the three
plugin/acceptance files, 72 passed).

## Next

Task order per the design baseline §10: one **real-algorithm reference loop**
(plugin admission through evaluation on an algorithm someone actually uses) →
composition and update semantics → a real execution backend → minimal
lifecycle and paper evidence. The first real algorithm has not been chosen
yet; role outputs, plugin typing, and the formal MOLINK protocol each need an
ADR before implementation.

## Zero-install usage

The package is never installed into any environment. All commands run from
the repository root against the read-only `openmm_dev` conda environment:

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python

# run the test suite
$PY -m pytest

# the hamir CLI (equivalently: PYTHONPATH=src $PY -m hamiltonianir ...)
./hamir validate examples/m0_demo.json
./hamir inspect examples/m0_demo.json --show-units --show-energy-terms
./hamir evaluate examples/m0_demo.json --positions examples/m0_demo_positions.json \
    --backend numpy --observables energy,forces,dudlambda
./hamir check examples/m0_demo.json --positions examples/m0_demo_positions.json \
    --rules units,force-gradient,lambda-gradient
./hamir reproduce evidence/m0/reproducers/case_0001.json
```

## Reproducibility

- Canonical units: length nm, energy kJ/mol, charge e, mass u, time ps,
  temperature K. The canonical model and reference use float64;
  backend precision follows the declared policy.
- Environment fingerprint: `scripts/env_fingerprint.py` writes
  `reproducibility/manifest.json`; validation reports embed its hash as
  `environment_id`.
- Reports contain no timestamps; identical environment + inputs give
  byte-identical reports.

## Layout

See `docs/CONSTRUCTION_PLAN.md` §3.1 for the annotated tree.

## License

MIT — see [LICENSE](LICENSE).
