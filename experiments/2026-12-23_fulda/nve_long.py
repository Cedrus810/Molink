"""TYK2 ML/MM 与纯 MM 的 1 ns NVE(Verlet)。nve_long.py <mm|ml> <步长 fs> [ps]:从 equil 出发,每 1 ps 记总能量与温度,分 10 段算漂移的误差。"""
import sys
R = "<repo>/experiments/2026-12-22_tyk2_mlmm"; HERE = "<repo>/experiments/2026-12-23_fulda/out"
name, dt, ps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1000
sys.path.insert(0, R); sys.argv = ["check.py", "none"]
src = open(f"{R}/check.py").read().split("\nmode = sys.argv[1]")[0]
exec(compile(src, f"{R}/check.py", "exec"), globals().update(__file__=f"{R}/check.py") or globals())
X, V = equil(); s = SYS(name); [s.removeForce(i) for i in reversed(range(s.getNumForces())) if isinstance(s.getForce(i), mm.CMMotionRemover)]
if name == "ml":
    attach(s, "mace_regcueq")
dof = 3 * s.getNumParticles() - s.getNumConstraints(); c = ctx(s, X, mm.VerletIntegrator(dt * 1e-3), V); it = c.getIntegrator(); it.step(int(1000 / dt))
rows = []; fh = open(f"{HERE}/nve_{name}_{dt:g}fs.csv", "w"); fh.write("time_ps,total_kJmol,temperature_K\n"); t0 = time.perf_counter()
for k in range(ps):
    it.step(int(1000 / dt)); st = c.getState(getEnergy=True); ke = st.getKineticEnergy()._value
    rows.append((st.getTime()._value, st.getPotentialEnergy()._value + ke, 2 * ke / dof / 8.314463e-3)); fh.write("%.3f,%r,%.3f\n" % rows[-1]); fh.flush()
r = np.array(rows); wall = time.perf_counter() - t0; block = [np.polyfit(b[:, 0], b[:, 1], 1)[0] for b in np.array_split(r, 10)]; fit = np.polyfit(r[:, 0], r[:, 1], 1)[0]
print(f"{name} {dt:g} fs, {ps} ps: drift {fit:+.3f} kJ/mol/ps (10 blocks {np.mean(block):+.3f} +- {np.std(block, ddof=1) / 10 ** 0.5:.3f}; per block {np.round(block, 2).tolist()}); T {r[:20, 2].mean():.2f} -> {r[-20:, 2].mean():.2f} K; {wall / ps / (1000 / dt) * 1e3:.4f} ms/step", flush=True)
