"""float32 坐标的分辨率带来多大的力差:同一个 32 原子模型,配体平移盒矢量(物理等价)。"""
import sys
sys.argv = ["check.py", "none"]
src = open("check.py").read().split('\nmode = sys.argv[1]')[0]
exec(compile(src, "check.py", "exec"))
X = np.load(f"{M}/pos_min.npy")[LIG]; F = []
for k in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 1], [0, 0, -1]):
    al = mm.System(); [al.addParticle(12.0) for _ in LIG]; al.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX]); attach(al, "mace_alone", False)
    x = X + np.array(k) @ BOX; e, f = ef(ctx(al, x), groups={5}); F.append(f); print(k, f"E {e:.4f}; coordinates up to {np.abs(x).max():.1f} nm; float32 rounding {np.abs(x.astype(np.float32) - x).max():.1e} nm; force vs no shift {np.abs(f - F[0]).max():.2f} of {np.abs(F[0]).max():.0f} kJ/mol/nm = {np.abs(f - F[0]).max() / np.abs(F[0]).max():.0e}")
