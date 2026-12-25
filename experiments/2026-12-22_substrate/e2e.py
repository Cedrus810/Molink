"""F1–F5 端到端(GPU):doctor → `molink run`(system_patches + 两个 pair 模型 + 计时 + 显存检查,中断续跑)→ 3 副本联合恢复点。
续跑判据:用 Verlet(Langevin 下 OpenMM 重排原子的时机在续跑后不同,随机力分到不同原子,见 resume_order.py),坐标差 ≤ 1e-6 nm
(resume_probe.py 实测 100 步内的单精度舍入 ≤ 2e-7);能量差 ≤ 0.1 kJ/mol(306 原子 × 约 2000 kJ/mol/nm × 1e-7 nm 的量级)。"""
import json, os, shutil, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, "<repo>/experiments/2026-12-22_compose/d5"]
import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
from common import M, SE, config, driver as base_driver, spec, system  # noqa: E402
from molink import compose  # noqa: E402
from molink.runtime import ensemble as E  # noqa: E402

fails = 0
from molink.doctor import device_arch  # noqa: E402
DIRS = [f"{M}/pair_{v}" for v in "xyv"] if device_arch() == 120 else [f"{SE}/{d}" for d in ("x_compact", "y_shared", "v_shared")]


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def add_bonds(s):
    f = mm.HarmonicBondForce()   # 前 10 个水分子的 O-H 键
    for w in range(10):
        for h in (1, 2):
            f.addBond(3 * w, 3 * w + h, 0.0957, 1000.0)
    s.addForce(f)
    return s


def driver(manifest, instance):
    b = base_driver(manifest, instance)
    add_bonds(b["system"])
    b["integrator"] = mm.VerletIntegrator(0.0005)
    return b


def make_spec():
    sp = spec(DIRS, cache_dir=f"{H}/out/cache", profiling=True, gpu_memory={"expected_mb": 2000, "min_free_mb": 500})
    region = list(range(12))
    sp["system_patches"] = [{"op": "mask_region_bonded", "atoms": region}, {"op": "add_nonbonded_exclusions", "atoms": region},
                            {"op": "assign_force_groups", "mapping": {"HarmonicBondForce": 5}}]
    sp["schedule"] = {"report": 20, "save": 40}
    return sp


def main():
    W = f"{H}/out/e2e"
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    json.dump(make_spec(), open(f"{W}/spec.json", "w"), indent=1)
    p = subprocess.run([sys.executable, "-m", "molink.cli", "doctor", "--compose", f"{W}/spec.json", "--check-nfs"], capture_output=True, text=True)
    print(p.stdout)
    check(p.returncode == 0, "doctor")
    from molink.cli import main as cli
    argv = ["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/spec.json", "--driver", "e2e:driver"]
    rc = [cli(argv + ["--total-steps", "200", "--out", f"{W}/a"]), cli(argv + ["--total-steps", "100", "--out", f"{W}/b"]),
          cli(argv + ["--total-steps", "200", "--out", f"{W}/b"])]
    rows = [[r.split(",") for r in open(f"{W}/{k}/energies.csv").read().strip().splitlines()[1:]] for k in "ab"]
    dE = max((abs(float(x[k]) - float(y[k])) for x, y in zip(*rows) for k in (2, 3)), default=9e9)
    check(rc == [0, 0, 0] and len(rows[0]) == len(rows[1]) == 10 and dE <= 0.1, f"molink run: interrupted vs continuous, largest energy difference {dE:.1e} kJ/mol")
    run, t = json.load(open(f"{W}/a/run.json")), json.load(open(f"{W}/a/timings.json"))["forces"][0]
    patch = json.load(open(f"{W}/a/system_patch.json"))["results"]
    check(patch[0]["masked"][0]["terms"] == list(range(8)) and patch[1]["pairs"] == 66, f"system_patch.json: {patch[0]['masked'][0]['of']} bonds, 8 masked, 66 pairs excluded")
    check(run["gpu_memory"]["process_mb"] is None or run["gpu_memory"]["process_mb"] > 0, f"run.json gpu_memory {run['gpu_memory']}")
    check(len(t["modules"]) >= 2 and all(m["time_us"]["mean"] > 0 for m in t["modules"]), f"timings.json: {len(t['modules'])} modules, {t['total_us']['mean']:.1f} us")

    # ---- 3 个 CUDA 副本
    R = 3
    sp = {k: v for k, v in make_spec().items() if k != "schedule"}
    sp["execution"].pop("profiling"), sp["execution"].pop("gpu_memory")

    def contexts():
        out = []
        for r in range(R):
            s = add_bonds(system("cubic"))
            compose.attach(sp, s, log=lambda m: None)
            g = mm.VerletIntegrator(0.0005)
            c = mm.Context(s, g, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
            c.setPositions(config("cubic")[2])
            c.setVelocitiesToTemperature(300 + 10 * r, 5 + r)
            out.append(c)
        return out

    exact = []

    def job(d, total, crash_at=None):
        ck, ctx = E.EnsembleCheckpoint(d, R, {"spec": "e2e"}), contexts()
        st, step = ck.load(), 0
        if st:
            st.restore(ctx)
            step = st.step
            exact.append(all(c.createCheckpoint() == rep["files"]["checkpoint"] for c, rep in zip(ctx, st.replicas)))
        while step < total:
            for c in ctx:
                c.getIntegrator().step(50)
            step += 50
            if step == crash_at:   # 前两个副本写完、第三个没写:作业在这里断掉
                for r in range(R - 1):
                    ck.prepare(r, step, {"checkpoint": ctx[r].createCheckpoint()})
                return None
            ck.save(step, ctx, {"round": step // 50})
        return [c.getState(getPositions=True, getVelocities=True) for c in ctx]
    ref = job(f"{W}/ens_a", 150)
    job(f"{W}/ens_b", 150, crash_at=100)
    at = json.load(open(f"{W}/ens_b/{E.STATE}"))["step"]
    got = job(f"{W}/ens_b", 150)
    dx = max(float(np.abs(a.getPositions(asNumpy=True)._value - b.getPositions(asNumpy=True)._value).max()) for a, b in zip(ref, got))
    check(at == 50 and exact == [True] and dx <= 1e-6, f"3 replicas: crash at 100 left step {at}; restored state identical to the saved one: {exact}; after resuming, largest position difference {dx:.1e} nm")
    print("e2e:", "ALL PASS" if not fails else f"{fails} FAIL")
    return bool(fails)


if __name__ == "__main__":
    sys.exit(main())
