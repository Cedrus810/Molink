"""P22 二阶导数,MACE 的振动频率(由 check.py 拆出):水里的丙氨酸二肽(2269 原子),22 个原子用 MACE-OFF24 medium(naive),其余 Amber。
对照:同一模型 float64 版的 Hv;float64 版自己再与它的力的差分比(独立于 jvp)。力场部分的对照:OpenMM double 精度的差分;力场加了 LJ 开关函数、
Ewald 容限取 1e-6,因为原样的力在截断处有跳变,差分会把它放大(mm_step.py、out/mm_step_181.txt)。
OpenMM 在 GPU;jax 按 JAX_PLATFORMS 在 CPU 或 GPU(run_gpu.sh)。速度只在 jax 用 GPU 时有意义。"""
import importlib.util, json, os, sys, tempfile, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink import compose
from molink.forces.hessian import ContextHessian
from molink.jaxmlp.hessian import HessianModel
sp_ = importlib.util.spec_from_file_location("region_check", "<repo>/experiments/2026-12-22_region/check.py")
src = open(sp_.origin, encoding="utf-8").read().split("\ndef inner_mm")[0]; R = {"__file__": sp_.origin}; exec(compile(src, sp_.origin, "exec"), R)   # 只取体系与配置
X, BOX, PEP, fails, T0 = R["X"].astype(np.float32).astype(float), R["BOX"], np.array(R["PEP"]), 0, time.time()   # float32 坐标:插件与 jax 看到的完全相同
MODEL = R["SPEC"]()["components"][0]["instance"]["model_dir"]; N = len(X)


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}   ({time.time() - T0:.0f} s)", flush=True)


import jax  # noqa: E402
print("jax", jax.__version__, jax.devices(), os.path.basename(MODEL), flush=True)
tmp = tempfile.mkdtemp(); meta = json.load(open(f"{MODEL}/meta.json")); meta["model_config"]["dtype"] = "float64"; json.dump(meta, open(f"{tmp}/meta.json", "w"))
def smooth():
    s = R["SYS"](); f, = [q for q in s.getForces() if isinstance(q, mm.NonbondedForce)]; f.setUseSwitchingFunction(True); f.setSwitchingDistance(0.75); f.setEwaldErrorTolerance(1e-6); return s


ml = smooth(); compose.attach(R["SPEC"](system_patches=R["PATCH"]), ml, log=lambda q: None)
c = R["ctx"](ml, X); H = ContextHessian(c, 66, 3e-4)
mm.LocalEnergyMinimizer.minimize(c, 0.5, 2000); mass = np.array([ml.getParticleMass(i)._value for i in range(N)])
t = time.time(); A = H.operator(PEP, mass).dense(); t = time.time() - t; lam = np.linalg.eigvalsh((A + A.T) / 2); nu = np.sign(lam) * np.sqrt(np.abs(lam)) / (2 * np.pi * 0.0299792458)
print(f"   peptide in its water, minimized: 66 columns in {t:.1f} s; wavenumbers (cm^-1) lowest {np.round(nu[:4]).tolist()}, highest {np.round(nu[-14:]).tolist()}", flush=True)
check((nu > 2700).sum() == 12, f"X-H stretches above 2700 cm^-1: {(nu > 2700).sum()} (the peptide has 10 C-H and 2 N-H)")

print("freq", "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
