# compiler/

Compiler/linker home (ARCH §13). **Deliberately empty for now.**

Per CONSTRUCTION_PLAN §0.3 (compiler last): IR, legality, and the v0
scheduler currently live in the Python package `molink/` so they can iterate
fast. The MLIR decision (ADR-002) is deferred until the B/C/D ablation data
exists — we migrate only what the data justifies.

Layout reserved:
- `frontend/` — Torch/JAX export -> Compute IR lowering
- `legality/` — if/when it outgrows `molink/legality.py`
- `partition/`, `fusion/`, `codegen/` — G3+ only
