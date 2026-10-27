#!/usr/bin/env python3
"""Benchmark harness (CONSTRUCTION_PLAN P0.2/P0.5): variant registry M/A/B/C/D/E.

The A-E slots are the ablation matrix (ARCH §11.1). The harness interface is
frozen at W2; later phases only implement runners, they don't change the
ruler. Variants:

  M  pure MM baseline (no external module)
  A  MM + openmm-torch (PythonTorchForce, fixed version)      -> needs torch
  B  A + torch-side CUDA graphs / compile (excludes free wins) -> needs torch
  C  native module, black-box enqueue (Phase 1)               -> TODO
  D  C + exported DAG, module-local rescheduling (Phase 2)    -> TODO
  E  full MOLINK relink incl. enhanced backend (Phase 3)      -> TODO

Output: runs/<stamp>-<variant>-<workload>/{result.json, steps.csv}
Instrumentation: NVTX ranges when available; per-chunk wall timing always.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import subprocess
import sys
import time

RUNNERS = {}
_CTX = {}  # harness context: e.g. {"workload": <dir>} for runners needing extras


def runner(name):
    def deco(fn):
        RUNNERS[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------- helpers --

def _nvtx():
    try:
        import torch.cuda.nvtx as nvtx
        return nvtx
    except Exception:
        class _Noop:
            def range_push(self, msg): return 0
            def range_pop(self): return 0
        return _Noop()


def _gpu_metadata() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
             "--format=csv,noheader"], text=True).strip().splitlines()[0]
        name, driver, cc = [x.strip() for x in out.split(",")]
        return {"gpu": name, "driver": driver, "compute_cap": cc}
    except Exception:
        return {"gpu": None, "driver": None, "compute_cap": None}


def _env_fingerprint() -> dict:
    fp = {"python": sys.version.split()[0]}
    try:
        import openmm
        fp["openmm"] = openmm.__version__
        fp["platform_name"] = openmm.Platform.getPlatformByName(
            os.environ.get("MOLINK_PLATFORM", "CUDA")).getName()
    except Exception as exc:
        fp["openmm"] = f"unavailable: {exc}"
    try:
        import torch
        fp["torch"] = torch.__version__
        fp["cuda_runtime"] = torch.version.cuda
    except Exception:
        fp["torch"] = None
    fp.update(_gpu_metadata())
    return fp


def _load_workload(workload_dir: str):
    import openmm as mm
    with open(os.path.join(workload_dir, "system.xml")) as fh:
        system = mm.XmlSerializer.deserialize(fh.read())
    with open(os.path.join(workload_dir, "state.xml")) as fh:
        state = mm.XmlSerializer.deserialize(fh.read())
    return system, state


def _run_steps(system, integrator, state, n_steps: int, chunk: int, nvtx) -> list:
    import openmm as mm
    platform = mm.Platform.getPlatformByName(os.environ.get("MOLINK_PLATFORM", "CUDA"))
    context = mm.Context(system, integrator, platform)
    # NOTE: context.setState(state) segfaults on openmmml mixed systems
    # (openmm 8.5.2 interplay bug, bisected 2026-10-25: setPositions +
    # setVelocities is fine). Apply state fields manually everywhere.
    context.setPositions(state.getPositions())
    context.setVelocities(state.getVelocities())
    try:
        context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors(asNumpy=True))
    except Exception:
        pass  # non-periodic state
    context.getState(getEnergy=True)  # warmup, excluded
    per_chunk = []
    done = 0
    while done < n_steps:
        c = min(chunk, n_steps - done)
        nvtx.range_push(f"chunk_{done}_{done + c}")
        t0 = time.perf_counter()
        integrator.step(c)
        context.getState(getEnergy=True)  # force sync so timing is honest
        per_chunk.append((c, time.perf_counter() - t0))
        nvtx.range_pop()
        done += c
    del context
    return per_chunk


def _write_outputs(out_dir: str, variant: str, workload: str, n_steps: int,
                   chunk: int, per_chunk: list, meta: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "steps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["chunk_steps", "wall_s", "steps_per_s"])
        for c, t in per_chunk:
            w.writerow([c, f"{t:.6f}", f"{c / t:.2f}"])
    total_steps = sum(c for c, _ in per_chunk)
    total_time = sum(t for _, t in per_chunk)
    result = {
        "variant": variant, "workload": workload, "requested_steps": n_steps,
        "chunk": chunk, "total_steps": total_steps, "wall_s": total_time,
        "steps_per_s": total_steps / total_time if total_time else None,
        "env": meta,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    with open(os.path.join(out_dir, "result.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return out_dir


# ---------------------------------------------------------------- variants --

@runner("M")
def run_pure_mm(system, state, n_steps, chunk, nvtx):
    import openmm as mm
    integ = mm.LangevinMiddleIntegrator(
        300 * mm.unit.kelvin, 1 / mm.unit.picosecond, 0.001 * mm.unit.picoseconds)
    return _run_steps(system, integ, state, n_steps, chunk, nvtx)


@runner("A")
def run_openmm_torch(system, state, n_steps, chunk, nvtx):
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise NotImplementedError(f"variant A needs torch ({exc})") from exc
    try:
        # openmm-torch 1.5: SWIG package is `openmmtorch`, exports TorchForce
        # only (PythonTorchForce arrives in newer releases; recorded here so
        # the ablation table knows exactly which path ran).
        from openmmtorch import TorchForce
    except ImportError as exc:
        raise NotImplementedError(f"variant A needs openmm-torch ({exc})") from exc
    model_path = os.path.join(os.path.dirname(__file__), "models", "harmonic_scripted.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"missing {model_path}; run bench/models/build_harmonic_model.py")
    force = TorchForce(model_path)
    system.addForce(force)
    import openmm as mm
    integ = mm.LangevinMiddleIntegrator(
        300 * mm.unit.kelvin, 1 / mm.unit.picosecond, 0.001 * mm.unit.picoseconds)
    return _run_steps(system, integ, state, n_steps, chunk, nvtx)


@runner("B")
def run_openmm_torch_graphs(system, state, n_steps, chunk, nvtx):
    # TODO(cluster): B = A + torch-side CUDA Graphs / torch.compile on the
    # scripted module; must be same openmm-torch version as A to isolate the
    # graph benefit (ARCH §11.1 row B).
    raise NotImplementedError("variant B: pending cluster-side work (W2 D5)")


@runner("A2")
def run_openmmml_mace_mixed(system, state, n_steps, chunk, nvtx):
    """MM + MLP hybrid load (ARCH §11.2 workload class 4): openmmml MACE on a
    30-atom ML region inside the MM system, via OpenMM PythonForce callback
    (the canonical 'outer cannot see into the MLP' path this project targets).
    Random model weights: performance load only — physics gates never run on
    this variant (HANDOFF §2)."""
    try:
        import torch
    except ImportError as exc:
        raise NotImplementedError(f"variant A2 needs torch ({exc})") from exc
    try:
        from openmmml import MLPotential
        from openmm.app import PDBFile
    except ImportError as exc:
        raise NotImplementedError(f"variant A2 needs openmmml ({exc})") from exc

    model_path = os.path.join(os.path.dirname(__file__), "models", "mace_random_small.model")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"missing {model_path}; run bench/models/build_random_mace.py")
    workload_dir = _CTX.get("workload")
    if not workload_dir:
        raise RuntimeError("workload dir not set (harness bug)")

    # openmmml's 'mace' backend torch.load()s the model file; torch>=2.6
    # defaults weights_only=True which rejects pickled MACE modules. We only
    # ever load files shipped in bench/models/ (trusted, self-generated), so
    # relaxing here is scoped and auditable.
    _orig_load = torch.load

    def _trusted_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _trusted_load
    try:
        topology = PDBFile(os.path.join(workload_dir, "topology.pdb")).topology
        potential = MLPotential("mace", modelPath=model_path)
        ml_atoms = list(range(30))  # ~10 waters: real mixed MM+MLP shape
        # returnEnergyType='energy': pretrained MACE models emit an
        # 'interaction_energy' key that our random local model does not
        # (verified: our forward returns energy/forces/... only).
        mixed_system = potential.createMixedSystem(
            topology, system, atoms=ml_atoms, forceGroup=1,
            returnEnergyType="energy")
    finally:
        torch.load = _orig_load

    import openmm as mm
    integ = mm.LangevinMiddleIntegrator(
        300 * mm.unit.kelvin, 1 / mm.unit.picosecond, 0.001 * mm.unit.picoseconds)
    return _run_steps(mixed_system, integ, state, n_steps, chunk, nvtx)


@runner("C")
def run_native_blackbox(system, state, n_steps, chunk, nvtx):
    raise NotImplementedError("variant C: needs Phase 1 native module + plugin")


@runner("D")
def run_native_dag(system, state, n_steps, chunk, nvtx):
    raise NotImplementedError("variant D: needs Phase 2 Scheduling IR runner")


@runner("E")
def run_molink_relink(system, state, n_steps, chunk, nvtx):
    raise NotImplementedError("variant E: needs Phase 3 enhanced backend")


# -------------------------------------------------------------------- main --

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workload", required=True, help="workload dir (system.xml+state.xml)")
    ap.add_argument("--variant", choices=sorted(RUNNERS), required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=100, help="steps per timing sample")
    ap.add_argument("--out", default=None, help="output dir (default runs/<stamp>)")
    args = ap.parse_args(argv)

    try:
        system, state = _load_workload(args.workload)
    except ImportError as exc:
        print(f"openmm unavailable on this node ({exc}); run on a compute node", file=sys.stderr)
        return 2

    nvtx = _nvtx()
    _CTX["workload"] = args.workload
    t0 = time.perf_counter()
    per_chunk = RUNNERS[args.variant](system, state, args.steps, args.chunk, nvtx)
    setup_s = time.perf_counter() - t0

    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or os.path.join("runs", f"{stamp}-{args.variant}-{os.path.basename(args.workload)}")
    path = _write_outputs(out_dir, args.variant, args.workload, args.steps, args.chunk,
                          per_chunk, _env_fingerprint() | {"setup_s": round(setup_s, 3)})
    total_steps = sum(c for c, _ in per_chunk)
    total_time = sum(t for _, t in per_chunk)
    print(f"variant {args.variant}: {total_steps} steps in {total_time:.2f}s "
          f"({total_steps / total_time:.1f} steps/s) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
