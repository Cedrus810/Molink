# runtime/

Native micro-runtime (ARCH §4.2): load modules, execute the plan DAG, manage
events/exceptions. **Phase 3 scope — not implemented yet.**

Until then, plan validation and dry-run execution live in the Python package:

```bash
PYTHONPATH=. python -m molink.cli plan validate build/plan.json
PYTHONPATH=. python -m molink.cli plan replay   build/plan.json
```

Planned layout:
- `core/` — device-agnostic executor: consumes plan.json + graph.json, event DAG
- `cuda/` — CUDA stream/event/pool wiring to OpenMM CudaContext (ADR-003)
- `cpu/`  — CPU task pool for verified-beneficial descriptor work only
