"""新旧库比较。力超限的例子要到 gap.txt 里核对是不是退化构型(最大特征值重根,RMSD 不可导)。"""
import numpy as np, sys
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
bad, wE, wF = [], 0, 0
for k in a.files:
    t, q = k.rsplit("/", 1)
    if q == "F":
        dF = np.abs(a[k] - b[k]).max(); dE = abs(float(a[t + "/E"]) - float(b[t + "/E"]))
        rE, rF = dE / max(abs(float(a[t + "/E"])), 1.0), dF / max(np.abs(a[k]).max(), 1.0)
        wE, wF = max(wE, rE), max(wF, rF)
        if not (np.isfinite(b[k]).all() and rE <= 1e-12 and rF <= 1e-10): bad.append((t, rE, rF))
print(f"{sum(k.endswith('/F') for k in a.files)} 例,能量最大差 {wE:.1e}(限 1e-12),力最大差 {wF:.1e}(限 1e-10;判据同 test_cv_group)")
for t in bad: print("  超限:", t)
for k in a.files:
    if k.endswith("/us"): print(f"  {k[:-3]}: 旧 {float(a[k]):.1f} → 新 {float(b[k]):.1f} µs({float(a[k]) / float(b[k]):.1f} 倍)")
print("PASS" if not bad else "FAIL")
