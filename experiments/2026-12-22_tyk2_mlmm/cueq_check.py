"""区域模型的 cueq 版对 CPU 参照(naive 版)。"""
import sys
sys.argv = ["check.py", "none"]
exec(compile(open("check.py").read().split('\nmode = sys.argv[1]')[0], "check.py", "exec"))
X = np.load(f"{M}/pos_min.npy"); ref = np.load(f"{M}/mace_reg/cpu_ref_a.npz"); s = SYS("ml"); attach(s, "mace_regcueq", False); e, F = ef(ctx(s, X), groups={5}); out = np.setdiff1d(np.arange(len(X)), LIG)
d = np.abs(F - ref["F"]).max() / np.abs(ref["F"]).max(); check(d <= 1e-3 and abs(e - float(ref["E"])) <= 1e-8 * abs(e) and not F[out].any(), f"cueq region model vs the CPU naive reference: energy {abs(e - float(ref['E'])):.1e} kJ/mol, force {d:.0e}; outside exactly 0")
