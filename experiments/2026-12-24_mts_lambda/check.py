"""TYK2–ejm_31 结合态,多时间步与 λ 一起用(docs/DESIGN_2026-12-23_MTS.md)。2080 Ti 用普通版 MACE,5090 用 cuEquivariance 版。
same          同一构型上比两种 λ 写法:switch_region_mm(原来的)与 subtract_region_mm + parameter(新的):能量、力、dU/dλ、各 λ 的能量;每种写法各算两遍看噪声
spec <文件>    隔 2 步(内步 2 fs)、Langevin 300 K 的组合配置,molink fe prepare 的输入"""
import json, os, sys  # noqa: E401
os.environ["LEG"] = "complex"; sys.path.insert(0, "<repo>/experiments/2026-12-23_tyk2_fe")
import numpy as np, openmm as mm  # noqa: E401,E402
import fe  # noqa: E402
from molink import compose  # noqa: E402


def spec():
    s = fe.spec(); s["system_patches"] = [{"op": "subtract_region_mm", "atoms": s["system_patches"][0]["atoms"], "force_group": 5, "parameter": "lam"}]
    s["schedule"] = {"report": 50, "save": 200}; s["mts"] = {"slow": [5], "every": 2, "step_ps": 0.002, "temperature": fe.T, "friction": 1.0}
    return s


def driver(m, i):
    x, box = fe.start()
    return {"system": fe.SYS(), "positions": x, "box": box, "platform": "CUDA", "properties": fe.PROP, "temperature": fe.T, "seed": 1}


def same():
    from molink.forces.states import States
    lams, got, (x, box) = (0.0, 0.5, 1.0), {}, fe.start()
    for name, sp in (("switch", fe.spec()), ("subtract", spec())):
        s = fe.SYS(); compose.attach(sp, s, log=lambda m: None)
        c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), fe.PROP); c.setPeriodicBoxVectors(*box); c.setPositions(x)
        r = {"E": [], "F": []}
        for lam in lams:
            for _ in range(2):
                c.setParameter("lam", lam); st = c.getState(getEnergy=True, getForces=True)
                r["E"].append(st.getPotentialEnergy()._value); r["F"].append(np.asarray(st.getForces(asNumpy=True)._value))
        v = States(c, [{"lam": k} for k in lams], ["lam"]).evaluate(); r["U"], r["dU"] = np.array(v["energies"]), np.array(v["derivatives"]["lam"]); got[name] = r
        if name == "subtract":
            f5 = c.getState(getForces=True, groups={5}); c.setParameter("lam", 0.0); st = c.getState(getEnergy=True, getForces=True, groups={5})
            print(f"slow group: lam 0 energy {st.getPotentialEnergy()._value:.3g}, largest force {np.abs(st.getForces(asNumpy=True)._value).max():.3g}; lam 1 largest force {np.abs(f5.getForces(asNumpy=True)._value).max():.0f} kJ/mol/nm")
        del c
    a, b = got["switch"], got["subtract"]
    for k, lam in enumerate(lams):
        d = lambda p, q, i, j: np.abs(p["F"][i] - q["F"][j]).max()  # noqa: E731
        print(f"lam {lam}: E {a['E'][2 * k]:.3f} kJ/mol; energy difference {b['E'][2 * k] - a['E'][2 * k]:+.4f} (repeats {a['E'][2 * k + 1] - a['E'][2 * k]:+.4f}, {b['E'][2 * k + 1] - b['E'][2 * k]:+.4f}); "
              f"largest force difference {d(a, b, 2 * k, 2 * k):.3f} (repeats {d(a, a, 2 * k, 2 * k + 1):.3f}, {d(b, b, 2 * k, 2 * k + 1):.3f}) of {np.abs(a['F'][2 * k]).max():.0f} kJ/mol/nm; "
              f"dU/dlam {a['dU'][k]:.4f} vs {b['dU'][k]:.4f}; states {b['U'][k] - a['U'][k]:+.4f}", flush=True)


if __name__ == "__main__":
    same() if sys.argv[1] == "same" else json.dump(spec(), open(sys.argv[2], "w"), indent=1)
