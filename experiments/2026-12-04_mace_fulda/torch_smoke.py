"""torch 臂冒烟(fulda,openmm_dev 180 副本):openmm-ml 建 Context,cubic 单点。用法:torch_smoke.py"""
import time
import numpy as np
import openmm as mm
import arms
t = time.perf_counter()
ctx = arms.context("torch", mm.VerletIntegrator(0.0005))
ctx.setPositions(arms.CONFS["cubic"])
e, f, x = arms.state(ctx)
print(f"torch arm: E_inter {e:.4f} kJ/mol, max|F| {np.abs(f).max():.3f}, setup+eval {time.perf_counter() - t:.1f} s", flush=True)
np.savez("torch_models/smoke_cubic.npz", E=e, F=f, x=x)
