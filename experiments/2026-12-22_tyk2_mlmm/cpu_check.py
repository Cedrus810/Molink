"""不用 GPU 的部分:补丁后的体系 = 全 MM − 配体内部 MM(CPU 平台,double 参照在 Reference)。"""
import re, sys
import numpy as np
src = open("check.py").read().split('\nmode = sys.argv[1]')[0].replace("from molink.doctor import device_arch\n", "device_arch = lambda: 0\n")
exec(compile(src, "check.py", "exec"))
from molink.jaxmlp.region import mm_terms_inside  # noqa: E402
from molink.system_patch import apply_patches  # noqa: E402
X = np.load(f"{M}/pos_min.npy"); s = SYS("ml"); print("before", mm_terms_inside(s, LIG)); apply_patches(s, PATCH); print("after ", mm_terms_inside(s, LIG))
ep, Fp = ef(ctx(s, X, platform="CPU")); em, Fm = ef(ctx(SYS("mm"), X, platform="CPU")); ei, Fi = inner_mm(X); want = Fm.copy(); want[LIG] -= Fi
print(f"E(patched) - E(MM) = {ep - em:.3f}, -E(ligand MM) = {-ei:.3f} kJ/mol; force difference {np.abs(Fp - want).max():.1e} of max {np.abs(want).max():.0f}")
