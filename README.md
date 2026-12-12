# MOLINK — Relinkable Heterogeneous Scheduling Runtime for OpenMM (research scaffold)

[English](README.md) | [简体中文](README.zh.md)

Project framing, design vocabulary, current scope, and paper evidence plan (2026-11-07):
[Project positioning and paper narrative](docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md).
The dated status sections below retain the earlier development snapshot.

MOLINK explores CPU/GPU heterogeneous execution for molecular simulation: a
system is split into modules (e.g. an ML region on GPU + classical MM
elsewhere), described by a module manifest, compiled into a scheduling IR,
checked for legality, and scheduled so independent regions can overlap.
Python side is implemented and unit-tested; the OpenMM/Torch path and CUDA
side are compilable skeletons awaiting GPU machines.

Merge update (2026-10-30): the active C++ OpenMM plugin is in
`projects/openmm-kokkos/`; `adapters/openmm_plugin/` is a retired skeleton.
The M1 snapshot passed its 83 CUDA checks; the M2 common-layer refactor remains
unbuilt and untested. See `experiments/2026-10-30_M2_validation/README.md`.

Update (2026-11-11): the openmm-kokkos plugin source is now tracked in the repository
(`projects/openmm-kokkos/` — neighbor-pair CUDA backend, kernel registration, reference
backends, tests and bench scripts; third-party sources, builds and benchmark artifacts stay
local). Neighbor-list design in `docs/NEIGHBOR_LIST_DESIGN.md`; neighbor pairs/perf RESULTS
under `experiments/`.

Update (2026-12-06): the fastest-moving line is the JAX-MLP export path
(`molink/jaxmlp/`, `docs/JAX_MLP_DESIGN.md`). **Route B: exported models may embed
vendor kernels** — the exporter accepts `--custom-call-lib cueq` and cuEquivariance's
`uniform_1d` runs in-process inside OpenMM (the MD process imports neither jax nor
torch). MACE-OFF24 medium (306 water molecules, RTX 5090): **cueq 1.914 ms/step** vs
pure-JAX 6.575 and openmm-ml+mace-torch 26.80; first-launch 79–556 s cut to 10–17 s
(`experiments/2026-12-04_cueq_cache/RESULTS.md`). Combined example: an existing JAX
potential + KERNELCRAFT bias in one Context (32-CV overhead ≈ +217 µs/step unfused).
Paper draft: `docs/PAPER_DRAFT_v5.md`; one-page status: `docs/STATE.md`; latest handoff:
`docs/HANDOFF_2026-12-04.md`.

Update (2026-12-09): three foundations are in place and usable — the MOLINK runtime,
KERNELCRAFT (`compiler/kernelcraft/`), HamiltonianIR (`physics/hamiltonianir/`) and
the JAX force-module base (`molink/jaxmlp/`, `sdk/modules/jax_mlp/`). Since 12-07:
`resume_from` validates the old restore point before changing anything, and `molink run`
writes per-step checkpoints; force modules can be admitted through HamiltonianIR
(ADR-008; pair_mlp and DPA4 pass on an RTX 2080 Ti and an RTX 5090); a JAX edge-capacity
overflow now stops a run before the result is committed; KERNELCRAFT gained a shared
torsion template (off by default: faster only for large CV sets), triclinic boxes and
device-side error reporting (ABI 14). `pair_radial="index"` brings MACE-OFF24 medium to
**1.785 ms/step** on the 5090. Evidence per item in `docs/STATE.md` §3.

> **Running cuEquivariance models requires `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**
> (set it in run scripts, not in code; see `experiments/2026-12-04_cueq_cache/RESULTS.md`).

- Architecture design: `MOLINK_ARCHITECTURE_DESIGN_v0.1.md`
- Construction plan: `MOLINK_CONSTRUCTION_PLAN_v0.1.md`
- KERNELCRAFT: design suite in `docs/KERNELCRAFT_*.md`, implementation in
  `compiler/kernelcraft/` (IR, lowering, CUDA backend, OpenMM seam); V0/V1 with host-side
  force regions, fusion and torsion operators
- HamiltonianIR: `physics/hamiltonianir/` (contracts and admission for observers and
  force providers; ADRs under its `docs/adr/`)
- Deliverables and audits: `docs/` (baseline audit, AOT dependency audit,
  OpenMM hook map, handoff execution plan; archive in `docs/archive/`)

## Layout

```
molink/     Python package: manifest, scheduling IR, legality, scheduler, cache, CLI;
            runtime/ (segment loop, checkpoints, molink run), forces/ and observer/ (module
            admission), jaxmlp/ (export path, JaxForce, cuEquivariance route)
schemas/    JSON Schema for module-manifest / schedule-ir
sdk/        C ABI headers, example modules and sdk/modules/jax_mlp (the JAX-MLP module)
adapters/   retired OpenMM plugin skeleton (build/load entrypoints disabled)
projects/   active OpenMM plugin implementation (openmm-kokkos merger)
compiler/   KERNELCRAFT: intra-step GPU execution-graph compiler (kernelcraft/)
physics/    HamiltonianIR: the contract layer that admits observers and force modules
bench/      harness: workload generation, run.py (variants M/A/B/C/D/E), nsys analysis
runtime/    placeholder at the top level (the runtime lives in molink/runtime/)
tests/      unittest (all pure-Python tests run without a GPU)
demos/      one-command demo
docs/       deliverables (sealed material in docs/archive/)
env/        environment lock table (Day 0)
```

## Quick verification (login node, no GPU needed)

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
# end-to-end: manifest validation -> merged IR -> legality -> scheduling -> plan.json -> dry-run replay
PYTHONPATH=. python -m molink.cli module inspect sdk/examples/tool_s/manifest.yaml
PYTHONPATH=. python -m molink.cli build --modules sdk/examples/tool_s/manifest.yaml --out build/
PYTHONPATH=. python -m molink.cli plan replay build/plan.json
bash demos/demo.sh
```

## Bench (requires an OpenMM machine)

```bash
python bench/workloads/generate.py --preset water_1k --out bench/workloads/water_1k
python bench/run.py --workload bench/workloads/water_1k --variant M --steps 2000
python bench/analyze.py report.nsys-rep --out runs/analysis.json
```

## Status highlights (2026-10-25)

- manifest / IR / legality / scheduler / cache / CLI: 48 unit tests green, demo passes.
- C ABI path (ctypes driving a real `.so`): energy rel < 1e-12, forces < 1e-6 vs oracle; negative tests pass.
- Tool S CUDA `.so`: compiles (sm_86 + sm_89); numerical validation pending a GPU node.
- Bench variant M: Reference 22.2 steps/s; CPU platform 534 steps/s @ water_1k.
- Bench variant A (openmm-torch 1.5 TorchForce): 21.2 steps/s Reference (~4.5% plugin tax).
- Bench variant A2 (MM+MLP hybrid, openmmml MACE on a 30-atom ML region): 2.1 steps/s Reference — MACE-dominated with no overlap, an empirical confirmation of the Tier 0 shape; surfaced two real bugs (Context.setState segfault on hybrid systems, returnEnergyType='energy').
- Anchor-2 descriptor MLP gold standard: hand-written numpy VJP == torch autograd (3.7e-16) == finite differences (1.3e-10).
- AOTInductor dependency audit: a pure C++ loader runs anchor2.pt2 with no Python process (4e-15 vs the numpy gold standard); artifacts have no libpython dependency but hard-link libtorch — see `docs/archive/docs/AOT_DEPENDENCY_AUDIT.md`.
- Variants B (CUDA Graphs) and C/D/E: pending GPU nodes / later phases. OpenMM plugin adapters remain skeletons.

GPU-node task package (T7) lives in `docs/archive/handoffs/HANDOFF_EXECUTION_PLAN.md` §3-T7 (sealed 2026-11-16; current status: `docs/INDEX.md`).

## License

MIT — see [LICENSE](LICENSE).
