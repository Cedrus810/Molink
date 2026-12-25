"""drift.py <目录>:只读 nve.py 存的 npz,不碰 GPU。整段漂移、10 段各自漂移的平均 ± 标准误、起伏、温度、最大力、键长偏离、墙钟。"""
import os, sys  # noqa: E401
import numpy as np
D = sys.argv[1]; kT = 8.314463e-3 * 300
for f in sorted(x for x in os.listdir(D) if x[0] == "s" and x.count("_") == 1 and x.endswith(".npz")):
    z = np.load(f"{D}/{f}"); a, dof = z["rows"], int(z["dof"]); t, E = a[:, 0], a[:, 1]; p = np.polyfit(t, E, 1)
    s = [np.polyfit(u, e, 1)[0] for u, e in zip(np.array_split(t, 10), np.array_split(E, 10))]
    T = 2 * a[:, 2] / dof / 8.314463e-3; F = a[:, 3]; b = a[:, 4]
    print(f"{f[:-4]:8s} n={len(a)} t={t[-1]:.1f}ps drift {p[0]:+.3f} (10 段 {np.mean(s):+.3f} ± {np.std(s, ddof=1) / 10 ** .5:.3f}; {min(s):+.2f}..{max(s):+.2f}) = {p[0] / dof / kT * 1e6:+.2f} ukT/ps/dof; "
          f"去漂移 rms {np.std(E - np.polyval(p, t)):.1f}; 段内 rms {np.mean([np.std(e - np.polyval(np.polyfit(u, e, 1), u)) for u, e in zip(np.array_split(t, 10), np.array_split(E, 10))]):.2f}; "
          f"E 末-初 {E[-20:].mean() - E[:20].mean():+.0f}; T {T[:200].mean():.1f}->{T[-200:].mean():.1f}; 力 中位 {np.median(F):.0f} 99% {np.percentile(F, 99):.0f} 最大 {F.max():.0f}; 键 99% {np.percentile(b, 99):.4f} 最大 {b.max():.4f}; 墙钟 {float(z['wall']):.0f}s {z['error']}")
