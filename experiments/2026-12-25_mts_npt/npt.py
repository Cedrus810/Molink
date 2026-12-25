"""恒压下的多时间步(P20):水里的丙氨酸二肽(2269 原子,22 个原子用 MACE-OFF24 medium naive)。npt.py <mm|mlmm|mts2> <ps>
Langevin 300 K、1/ps,内步 1 fs;MonteCarloBarostat 1.01325 bar,每 25 步(mts2 是 25 个外步 = 50 fs)试一次。丢掉前 20 ps。
mts2:慢力组 = 模型 − 区域内 MM,隔 2 步。报体积、密度、温度(误差 = 8 段平均的标准误),每步耗时(没有独占检查,只供参考)。"""
import importlib.util, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink import compose, mts
P = "<repo>/experiments/2026-12-22_region/check.py"
src = open(P, encoding="utf-8").read().split("\ndef inner_mm")[0]; R = {"__file__": P}; exec(compile(src, P, "exec"), R)   # 只取体系与配置
leg, ps = sys.argv[1], float(sys.argv[2]); T = 300.0; PEP = [int(i) for i in R["PEP"]]
s = R["SYS"]()
if leg == "mlmm":
    compose.attach(R["SPEC"](system_patches=R["PATCH"]), s, log=lambda m: None)
elif leg == "mts2":
    compose.attach(R["SPEC"](system_patches=[{"op": "subtract_region_mm", "atoms": PEP, "force_group": 5}]), s, log=lambda m: None)
b = mm.MonteCarloBarostat(1.01325, T, 25); b.setRandomNumberSeed(11); s.addForce(b); n = 2 if leg == "mts2" else 1
it = mts.integrator(s, [5], 2, 0.001, T, 1.0) if n == 2 else mm.LangevinMiddleIntegrator(T, 1.0, 0.001); it.setRandomNumberSeed(12)
c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}); c.setPeriodicBoxVectors(*np.asarray(R["BOX"])); c.setPositions(R["X"])
mm.LocalEnergyMinimizer.minimize(c, 10.0, 200); c.setVelocitiesToTemperature(T, 13)
mass = sum(s.getParticleMass(i)._value for i in range(s.getNumParticles())); dof = 3 * s.getNumParticles() - s.getNumConstraints() - (3 if any(isinstance(f, mm.CMMotionRemover) for f in s.getForces()) else 0)
it.step(int(20 / 0.001 / n)); t0, V, K = time.perf_counter(), [], []
for _ in range(int(ps * 5)):
    it.step(int(0.2 / 0.001 / n)); st = c.getState(getEnergy=True); V.append(st.getPeriodicBoxVolume()._value); K.append(2 * st.getKineticEnergy()._value / dof / 8.31446e-3)
ms = (time.perf_counter() - t0) / (ps / 0.001) * 1e3; V, K = np.array(V), np.array(K)
m = lambda a: (a.mean(), np.std([x.mean() for x in np.array_split(a, 8)], ddof=1) / 8 ** 0.5)  # noqa: E731
print(f"{leg:5s} {ps:g} ps: volume %.3f +- %.3f nm^3, sd {V.std():.3f}; density %.4f +- %.4f g/mL; T %.1f +- %.1f K; {ms:.3f} ms per fs" % (*m(V), *m(mass / V * 1.66053907e-3), *m(K)), flush=True)
