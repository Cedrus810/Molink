"""TYK2–ejm_31 的 MM → ML/MM 自由能校正。LEG = solvent | complex。fe.py <equil|spec|timing> [参数]
equil          溶液腿:全 MM NPT 200 ps 定盒子,再 NVT 100 ps;存 out/equil_solvent.npz(结合态用 12-22 平衡好的)
spec <文件>    这条腿的组合配置(molink fe prepare 的输入)
timing <步数>  λ = 0.5 时每步耗时,和取一次全部 λ 能量的耗时
driver 给 `molink run`:Langevin 300 K、1/ps、2 fs;配体的 X–H 约束在全部 λ 下保留(约束不能随 λ 变),两条腿相同。"""
import json, os, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink.doctor import device_arch
H = os.path.dirname(os.path.abspath(__file__)); C = f"{H}/../2026-12-22_tyk2_mlmm"; LEG = os.environ["LEG"]; T = 300.0
FILES = {"solvent": (f"{H}/models/solvent_mm.xml", f"{H}/models/solvent_region.json", f"{H}/out/equil_solvent.npz"),
         "complex": (f"{C}/models/system_mm.xml", f"{C}/models/region.json", f"{C}/out/equil_sm_120.npz")}[LEG]
MODELS = {"solvent": f"{H}/models/solvent_{{}}", "complex": f"{C}/models/mace_reg{{}}"}[LEG]
SYS = lambda: mm.XmlSerializer.deserialize(open(FILES[0]).read())  # noqa: E731
PROP = {"Precision": "mixed"}


def start():
    z = np.load(FILES[2])
    return z["x"], z["box"] if "box" in z.files else np.load(f"{C}/models/box.npy")


def spec():
    a = f"sm_{device_arch()}"; kind = os.environ.get("MODEL", "cueq" if a == "sm_120" else "naive")
    d = MODELS.format({"cueq": "cueq", "naive": "naive" if LEG == "solvent" else ""}[kind]) + f"_{a}"; lig = json.load(open(FILES[1]))["atoms"]
    return {"molink_compose": 1, "execution": {"edge_sharing": "none", "concurrency": False}, "schedule": {"report": 1000, "save": 25000},
            "system_patches": [{"op": "switch_region_mm", "atoms": lig, "parameter": "lam"}],
            "components": [{"id": "mace", "manifest": "jax_mlp", "weight": {"parameter": "lam", "default": 0.0}, "instance": {"periodic": True, "model_dir": os.path.abspath(d), "force_group": 5}}]}


def driver(m, i):
    lam = i["components"][0]["weight"]["default"]; x, box = start(); it = mm.LangevinMiddleIntegrator(T, 1.0, 0.002); seed = 1 + round(1000 * lam); it.setRandomNumberSeed(seed)
    return {"system": SYS(), "positions": x, "box": box, "integrator": it, "platform": "CUDA", "properties": PROP, "temperature": T, "seed": seed}


mode = sys.argv[1] if __name__ == "__main__" else ""
if mode == "equil":
    s, x = SYS(), np.load(f"{H}/models/solvent_pos.npy"); dof = 3 * s.getNumParticles() - s.getNumConstraints() - 3; b = s.addForce(mm.MonteCarloBarostat(1.01325, T, 25))
    it = mm.LangevinMiddleIntegrator(T, 1.0, 0.002); it.setRandomNumberSeed(7); c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), PROP); c.setPositions(x); c.setVelocitiesToTemperature(T, 7)
    it.step(50000); L = []
    for _ in range(100):
        it.step(500); L.append(c.getState().getPeriodicBoxVectors()[0][0]._value)
    st = c.getState(getPositions=True); box = np.eye(3) * np.mean(L); old = st.getPeriodicBoxVectors()[0][0]._value; print(f"NPT 200 ps: box {np.mean(L):.4f} nm (+- {np.std(L):.4f})")
    s.removeForce(b); it = mm.LangevinMiddleIntegrator(T, 1.0, 0.002); it.setRandomNumberSeed(8); c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), PROP); c.setPeriodicBoxVectors(*box)
    c.setPositions(np.asarray(st.getPositions(asNumpy=True)._value) * (box[0, 0] / old)); mm.LocalEnergyMinimizer.minimize(c, 10.0, 200); c.setVelocitiesToTemperature(T, 8)
    for _ in range(4):
        it.step(12500); q = c.getState(getEnergy=True); print(f"  NVT {q.getTime()._value:.0f} ps: E {q.getPotentialEnergy()._value:.0f} kJ/mol, T {2 * q.getKineticEnergy()._value / dof / 8.314463e-3:.0f} K", flush=True)
    np.savez(f"{H}/out/equil_solvent.npz", x=np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value), box=box)
elif mode == "spec":
    json.dump(spec(), open(sys.argv[2], "w"), indent=1)
elif mode == "timing":
    from molink import compose
    from molink.forces.states import States
    sp = spec(); sp["components"][0]["weight"]["default"] = sp["system_patches"][0]["default"] = 0.5; b = driver(None, sp); s = b["system"]; compose.attach(sp, s, log=lambda m: None)
    c = mm.Context(s, b["integrator"], mm.Platform.getPlatformByName("CUDA"), PROP); c.setPeriodicBoxVectors(*b["box"]); c.setPositions(b["positions"]); c.setVelocitiesToTemperature(T, 1); it, n = b["integrator"], int(sys.argv[2])
    st = States(c, [{"lam": v} for v in np.linspace(0, 1, 11)], ["lam"]); it.step(300); st.evaluate(); r, e = [], []
    for _ in range(5):
        t = time.perf_counter(); it.step(n); c.getState(getEnergy=True); r.append((time.perf_counter() - t) / n * 1e3); t = time.perf_counter(); st.evaluate(); e.append((time.perf_counter() - t) * 1e3)
    print(f"{LEG} {os.path.basename(sp['components'][0]['instance']['model_dir'])}: {np.median(r):.4f} ms/step ({min(r):.4f}-{max(r):.4f}); energies at 11 lambdas {np.median(e):.2f} ms ({st.evaluations} evaluations)", flush=True)
