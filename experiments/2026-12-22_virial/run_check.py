"""`molink run` 带维里:两个 pair 模型(共享边向量)写 virial.csv;40 步中断续到 80;最后一行与同一坐标下另建 Context 的维里一致。"""
import json, os, shutil, sys
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, "<repo>/experiments/2026-12-22_compose/d5"]
import numpy as np, openmm as mm  # noqa: E401,E402
from common import driver as base, spec, system  # noqa: E402
from molink import compose  # noqa: E402
from molink.cli import main  # noqa: E402
from molink.doctor import device_arch  # noqa: E402
from molink.forces import quantities  # noqa: E402


def driver(m, i):
    b = base(m, i)
    b["integrator"] = mm.VerletIntegrator(0.0005)
    return b


if __name__ == "__main__":
    W = f"{H}/out/run_{device_arch()}"
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    sp = spec([f"{H}/models/pair_v_sm_{device_arch()}"], n=2, report_virial=True, report_atom_energies=True, profiling=True, concurrency=True)
    sp["schedule"] = {"report": 10, "save": 20}
    json.dump(sp, open(f"{W}/spec.json", "w"))
    argv = ["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/spec.json", "--driver", "run_check:driver"]
    rc = [main(argv + ["--total-steps", str(n), "--out", f"{W}/{k}"]) for k, n in (("a", 80), ("b", 40), ("b", 80))]
    A, B = (np.loadtxt(f"{W}/{k}/virial.csv", delimiter=",", skiprows=1) for k in "ab")
    st = json.load(open(f"{W}/a/state.json"))
    s = system("cubic")
    compose.attach({k: v for k, v in sp.items() if k != "schedule"}, s, log=lambda m: None)
    c = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
    c.loadCheckpoint(open(f"{W}/a/{st['checkpoint']}", "rb").read())
    e = c.getState(getEnergy=True).getPotentialEnergy()._value
    w, ea = quantities.virial(c), quantities.atom_energies(c)
    r1, r2 = np.abs(A - B)[:, 1:].max() / np.abs(A[:, 1:]).max(), np.abs(w.ravel() - A[-1, 1:]).max() / np.abs(w).max()
    ok = rc == [0, 0, 0] and A.shape == B.shape == (8, 10) and r1 <= 1e-5 and r2 <= 1e-6 and abs(ea.sum() - e) <= 1e-9 * abs(e)
    print(f"interrupted vs continuous {r1:.1e}; last row vs a new Context {r2:.1e}; sum of atom energies {ea.sum():.6f} = {e:.6f}; timings.json {os.path.isfile(f'{W}/a/timings.json')}")
    print("run", "PASS" if ok else f"FAIL {rc} {A.shape} {B.shape}")
    sys.exit(not ok)
