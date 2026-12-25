"""回归里两处失败的原因。1 同一设置重复建 Context,能量 / 力逐位相同吗(要与不要维里两种);2 MACE 每原子能量之和 - 总能量 的刻度。"""
import sys
sys.argv = ["check.py", "pair"]
R = "<repo>/experiments"
src = open(f"{R}/2026-12-22_virial/check.py").read().split("\nfrom molink.doctor import device_arch")[0]
exec(compile(src, "vcheck", "exec"))
from molink.doctor import device_arch  # noqa: E402
A = f"_sm_{device_arch()}"; d = f"{V}/pair_v{A}"
E = {q: [energy_forces(ctx([d], q=q)) for _ in range(12)] for q in (True, False)}
for q, r in E.items():
    print(f"quantities {q}: 12 Contexts, energies {sorted({x[0].hex() for x in r})}; forces all equal {all(np.array_equal(x[1], r[0][1]) for x in r)}")
print("spread over all 24:", max(x[0] for r in E.values() for x in r) - min(x[0] for r in E.values() for x in r), "kJ/mol; forces on/off equal", np.array_equal(E[True][0][1], E[False][0][1]))
z = np.load(f"{R}/2026-12-22_region/models/mace_reg/cpu_ref_a.npz"); e = float(z["E"]); ev = 96.48533212
print(f"MACE region, CPU reference: sum of atom energies - E = {z['atom_energies'].sum() - e:.3e} kJ/mol; 2^-16 eV = {2.0 ** -16 * ev:.3e} kJ/mol (float32 step for 128-256 eV); old limit 1e-9 |E| = {1e-9 * abs(e):.3e}")
