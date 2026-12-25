"""独立力模块的开发工具(2026-12-23;docs/SDK_MODULE_GUIDE.md):

  molink sdk new NAME [--dir D] [--kind bonds|particles]   生成能直接编译的模板:module.cu、reference.py、CMakeLists.txt
                                     bonds:参数写在 config 里;particles:每粒子参数 + 一张表
  molink sdk build DIR [--archs …]   编译成 DIR/build/libmolink_NAME.so(只用 CPU)
  molink sdk check DIR [--platform CUDA|Reference|CPU]   在 GPU 上验收,结果写 DIR/check.json

验收的对照物是 reference.py 里的能量函数(numpy,float64);力与维里由它中心差分得到。模块收到的坐标是 float32,所以参照也用
舍入到 float32 的坐标。容差不是写死的,逐个体系现场量:坐标随机动一个 float32 刻度时参照结果的变化 × 10,加上差分自己的误差
(步长 h 与 2h 之差)和输出的 float32 舍入。reference.py 里可以写 TOLERANCE = {"energy": kJ/mol, "force": kJ/mol/nm} 放宽(取大的那个),
例如内部用 float32 大量累加的模块。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "sdk", "template")
FILES = ("module.cu", "reference.py", "CMakeLists.txt")
KINDS = {"bonds": TEMPLATE, "particles": os.path.join(ROOT, "sdk", "template_particles")}   # 没有的文件(CMakeLists.txt)用 bonds 的
H = 1e-4   # nm,差分步长;误差由 h 与 2h 之差现场估计,计进容差
EPS32 = 2.0 ** -23


def new(name: str, dest: str | None = None, kind: str = "bonds") -> str:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}; got {kind!r}")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"module name must be lower-case letters, digits and _, starting with a letter; got {name!r}")
    dest = os.path.abspath(dest or name)
    if os.path.isdir(dest) and os.listdir(dest):
        raise ValueError(f"{dest} exists and is not empty")
    os.makedirs(dest, exist_ok=True)
    cls = "".join(w.capitalize() for w in name.split("_"))
    for f in FILES:
        own = os.path.join(KINDS[kind], f)
        with open(own if os.path.isfile(own) else os.path.join(TEMPLATE, f), encoding="utf-8") as fh:
            t = fh.read()
        with open(os.path.join(dest, f), "w", encoding="utf-8") as fh:
            fh.write(t.replace("@NAME@", name).replace("@CLASS@", cls))
    return dest


def build(d: str, archs: str | None = None, prefix: str | None = None, jobs: int = 4) -> str:
    """cmake 配置 + 编译,用 conda 环境里的 g++ 与 nvcc(避免系统 g++ 编出带 AVX-512 的产物而在其他机器无法运行)。返回 .so 路径。"""
    d = os.path.abspath(d)
    prefix = prefix or os.environ.get("OPENMM_DIR") or sys.prefix
    cxx, nvcc = os.path.join(prefix, "bin", "x86_64-conda-linux-gnu-c++"), os.path.join(prefix, "bin", "nvcc")
    for p in (cxx, nvcc):
        if not os.path.isfile(p):
            raise ValueError(f"{p} not found: give the conda environment with the compilers (--prefix or OPENMM_DIR)")
    b = os.path.join(d, "build")
    env = {**os.environ, "PATH": os.path.join(prefix, "bin") + os.pathsep + os.environ.get("PATH", "")}
    steps = [["cmake", "-S", d, "-B", b, "-G", "Unix Makefiles", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
              f"-DCMAKE_CUDA_HOST_COMPILER={cxx}", f"-DMOLINK_SDK_INCLUDE={os.path.join(ROOT, 'sdk', 'include')}", f"-DMOLINK_RPATH={os.path.join(prefix, 'lib')}"]
             + ([f"-DMOLINK_CUDA_ARCHS={archs.replace(',', ';')}"] if archs else []), ["cmake", "--build", b, "--parallel", str(jobs)]]
    os.makedirs(b, exist_ok=True)
    log = os.path.join(b, "build.log")
    with open(log, "w") as fh:
        for s in steps:
            fh.flush()
            if subprocess.run(s, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode:
                raise RuntimeError(f"build failed, see {log}:\n" + "\n".join(open(log).read().splitlines()[-25:]))
    return library(d)


def library(d: str) -> str:
    found = sorted(glob.glob(os.path.join(os.path.abspath(d), "build", "libmolink_*.so")))
    if len(found) != 1:
        raise ValueError(f"expected one libmolink_*.so in {d}/build, found {found or 'none'}: run `molink sdk build {d}`")
    return found[0]


def load_reference(d: str):
    import importlib.util
    p = os.path.join(os.path.abspath(d), "reference.py")
    spec = importlib.util.spec_from_file_location("molink_sdk_reference_" + re.sub(r"\W", "_", p), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- 参照:差分与噪声 ----

def _gradient(fn, x, h):
    import numpy as np
    g = np.zeros(x.size)
    for k in range(x.size):
        a, b = x.copy().ravel(), x.copy().ravel()
        a[k] += h; b[k] -= h
        g[k] = (fn(a.reshape(x.shape)) - fn(b.reshape(x.shape))) / (a[k] - b[k])
    return g.reshape(x.shape)


def expected(energy, x, box, config, g, tolerance=None, virial=False, seed=0) -> dict:
    """参照值与容差(见文件头)。x 先舍入到 float32。"""
    import numpy as np
    x = np.asarray(np.asarray(x, dtype=np.float32), dtype=float)
    box = None if box is None else np.asarray(box, dtype=float)
    tol = tolerance or {}
    e = lambda q: float(energy(q, box, config, g))  # noqa: E731
    rng = np.random.default_rng(seed)
    moved = [x + rng.choice([-1.0, 1.0], x.shape) * np.spacing(np.abs(x).astype(np.float32)).astype(float) for _ in range(2)]
    E, G = e(x), _gradient(e, x, H)
    fd = np.abs(G - _gradient(e, x, 2 * H)).max()
    out = {"energy": E, "forces": -G,
           "energy_tol": max(10 * max(abs(e(q) - E) for q in moved) + 4 * EPS32 * abs(E), tol.get("energy", 0.0)),
           "force_tol": max(10 * max(np.abs(_gradient(e, q, H) - G).max() for q in moved) + fd + 4 * EPS32 * np.abs(G).max() + 2.0 ** -31, tol.get("force", 0.0))}
    if virial and box is not None:
        s = x @ np.linalg.inv(box)
        # float32 坐标动一个刻度时 ∂E/∂h 的变化用力的噪声估:∂E/∂h = Σ sᵢ gᵢ
        w = lambda hh: float(energy(s @ hh, hh, config, g))  # noqa: E731
        V = _gradient(w, box, H)
        out["virial"] = V
        ev = lambda q: _gradient(lambda hh: float(energy(q @ np.linalg.inv(box) @ hh, hh, config, g)), box, H)  # noqa: E731
        out["virial_tol"] = 10 * max(np.abs(ev(q) - V).max() for q in moved) + np.abs(V - _gradient(w, box, 2 * H)).max() + 4 * EPS32 * np.abs(V).max()
    return out


# ---- 验收 ----

class _Log:
    def __init__(self):
        self.items = []

    def __call__(self, ok, what):
        self.items.append({"ok": bool(ok), "check": what})
        print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def _data(case: dict) -> dict:
    """体系里的 per_particle、tables(module_graph 的同名键),数组变成列表(要能写进 JSON)。"""
    import numpy as np
    plain = lambda d: {**d, "values": np.asarray(d["values"], float).tolist()}  # noqa: E731
    return {**({"per_particle": plain(case["per_particle"])} if case.get("per_particle") else {}),
            **({"tables": [plain(t) for t in case["tables"]]} if case.get("tables") else {})}


def known(case: dict) -> dict:
    """参照的 energy() 收到的 config:体系的 config,加上 per_particle、tables。"""
    return {**case["config"], **_data(case)}


def instance(lib: str, case: dict, names: dict, **kw) -> dict:
    return {"modules": [{"library": lib, "config": case["config"], "globals": names, **_data(case)}], **kw}


def check(d: str, platform: str = "CUDA", precision: str = "mixed") -> int:
    import numpy as np
    import openmm as mm

    from molink import doctor
    from molink.forces.entries import module_graph
    lib, ref, log = library(d), load_reference(d), _Log()
    if os.path.getmtime(lib) < os.path.getmtime(os.path.join(d, "module.cu")):
        print("NOTE: module.cu is newer than the library; `molink sdk build` first if it changed")
    rep = doctor.diagnose(libs=[lib], manifest=os.devnull)
    log(not rep.errors, "library: runs on this machine, exports the ABI" if not rep.errors else "library:\n" + rep.text())
    if rep.errors:
        return _finish(d, lib, log, {}, platform)
    names = dict(getattr(ref, "GLOBALS", {}))
    tol, cases = getattr(ref, "TOLERANCE", None), ref.cases()
    props = {"Precision": precision} if platform == "CUDA" else {}
    kept, caps = [], {}

    def context(case, extra):
        s = mm.System()
        x, box = np.asarray(case["positions"], float), case.get("box")
        nb = mm.NonbondedForce()   # 没有相互作用,只为让 CUDA 平台照常排原子序
        nb.setNonbondedMethod(nb.NoCutoff if box is None else nb.CutoffPeriodic)
        if box is not None:
            s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*map(float, v)) for v in box])
            nb.setCutoffDistance(0.45 * min(box[0][0], box[1][1], box[2][2]))
        for _ in x:
            s.addParticle(12.0); nb.addParticle(0.0, 0.1, 0.0)
        s.addForce(nb)
        f, = module_graph.build(instance(lib, case, names, **extra), s)
        f.setForceGroup(1)
        i = s.addForce(f)
        c = mm.Context(s, mm.VerletIntegrator(1e-6), mm.Platform.getPlatformByName(platform), props)
        c.setPositions(x)
        import molinkforce
        return c, molinkforce.MOLINKForce.cast(s.getForce(i))

    def measure(c):
        st = c.getState(getEnergy=True, getForces=True, groups={1})
        return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)

    def compare(c, case, g, what, **kw):
        x = np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
        w = expected(ref.energy, x, case.get("box"), known(case), g, tol, **kw)
        e, f = measure(c)
        de, df = abs(e - w["energy"]), np.abs(f - w["forces"])
        a = int(df.max(axis=1).argmax())
        log(np.isfinite(e) and np.isfinite(f).all() and de <= w["energy_tol"] and df.max() <= w["force_tol"],
            f"{what}: energy {e:.6g}, off by {de:.1e} (tolerance {w['energy_tol']:.1e}); force off by {df.max():.1e} at atom {a} (tolerance {w['force_tol']:.1e}, largest {np.abs(w['forces']).max():.3g})")
        return w

    for n, case in enumerate(cases):
        what, box = case.get("name", f"case {n}"), case.get("box")
        slanted = box is not None and np.abs(np.asarray(box, float) - np.diag(np.diag(np.asarray(box, float)))).max() > 0
        try:
            c, f = context(case, {})
        except Exception as e:  # noqa: BLE001 - 建不起来就是这一项没过
            refused = slanted and "triclinic" in str(e)
            log(refused, f"{what}: " + ("the module states it has no triclinic support and is refused" if refused else f"cannot create the Context: {e}"))
            continue
        caps = json.loads(f.getModuleInfo(c, 0)) if hasattr(f, "getModuleInfo") else {}
        try:
            compare(c, case, names, what)
            if case.get("globals"):
                g = {**names, **case["globals"]}
                [c.setParameter(k, float(v)) for k, v in g.items()]
                compare(c, case, g, f"{what}, globals {case['globals']}")
                [c.setParameter(k, float(v)) for k, v in names.items()]
            c.getIntegrator().step(300)   # 过了 OpenMM 重排原子的步数(250),步长小到构型几乎不动
            compare(c, case, names, f"{what}, after 300 steps (atoms reordered)")
            kept.append((what, case, c, measure(c)))
            _quantities(log, what, case, names, ref, tol, context, compare, expected)
        except Exception as e:  # noqa: BLE001
            log(False, f"{what}: {e}")
    if len({json.dumps(known(k[1]), sort_keys=True, default=str) for k in kept}) < 2:
        print("NOTE: every case has the same config, so state shared by mistake between instances would not show; give the cases different configs")
    if len(kept) > 1:   # 几个 Context 同时活着、交错评估:实例之间没有共用状态
        bad = [w for w, case, c, (e, F) in kept for e2, F2 in [measure(c)]
               if abs(e2 - e) > 1e-12 * max(1.0, abs(e)) + 4 * EPS32 * abs(e) or np.abs(F2 - F).max() > 2.0 ** -31 + 4 * EPS32 * np.abs(F).max()]
        log(not bad, f"{len(kept)} Contexts alive at once, evaluated in turn: " + ("each repeats its own result" if not bad else f"changed: {bad}"))
    if kept:
        what, case, c, (e, F) = kept[0]
        s2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(c.getSystem()))
        c2 = mm.Context(s2, mm.VerletIntegrator(1e-6), mm.Platform.getPlatformByName(platform), props)
        c2.setPositions(c.getState(getPositions=True).getPositions(asNumpy=True))
        e2, F2 = measure(c2)
        log(abs(e2 - e) <= 4 * EPS32 * abs(e) + 1e-9 and np.abs(F2 - F).max() <= 2.0 ** -31 + 4 * EPS32 * np.abs(F).max(), "System XML round trip: same energy and forces")
    return _finish(d, lib, log, caps, platform, instance(lib, cases[0], names) if cases else None)


def _quantities(log, what, case, names, ref, tol, context, compare, expected) -> None:
    """模块自报能写维里 / 每原子能量时核对。"""
    import numpy as np
    for key, title in (("report_virial", "virial"), ("report_atom_energies", "atom energies"), ("derivatives", "parameter derivatives")):
        if key == "report_virial" and case.get("box") is None or key == "derivatives" and not names:
            continue
        try:
            c, f = context(case, {key: list(names) if key == "derivatives" else True})
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {what}, {title}: not provided ({str(e).splitlines()[0][:140]})", flush=True)
            continue
        if key == "derivatives":   # 参照:能量对参数差分,步长 H 与 2H 之差作误差;OpenMM 汇总的与模块自己的都比
            got = dict(c.getState(getParameterDerivatives=True, groups={1}).getEnergyParameterDerivatives())
            x = np.asarray(np.asarray(case["positions"], np.float32), float)
            for k, n in enumerate(names):
                d = lambda h: (float(ref.energy(x, case.get("box"), known(case), {**names, n: names[n] + h}))  # noqa: E731
                               - float(ref.energy(x, case.get("box"), known(case), {**names, n: names[n] - h}))) / (2 * h)
                w = d(1e-3)
                t = abs(w - d(2e-3)) + 4 * EPS32 * abs(w) + expected(ref.energy, x, case.get("box"), known(case), names, tol)["energy_tol"] / max(abs(names[n]), 1.0)
                off = max(abs(got[n] - w), abs(f.getModuleParameterDerivatives(c, 0)[k] - w))
                log(off <= t, f"{what}: dE/d{n} off by {off:.1e} (tolerance {t:.1e}, value {w:.3g})")
            continue
        e = c.getState(getEnergy=True, getForces=True, groups={1}).getPotentialEnergy()._value
        w = expected(ref.energy, np.asarray(case["positions"], float), case.get("box"), known(case), names, tol, virial=key == "report_virial")
        if key == "report_virial":
            v = np.asarray(f.getModuleVirial(c, 0)).reshape(3, 3)
            off = np.abs(v - w["virial"]).max()
            log(off <= w["virial_tol"], f"{what}: dE/dh off by {off:.1e} (tolerance {w['virial_tol']:.1e}, largest {np.abs(w['virial']).max():.3g})")
        else:
            a = np.asarray(f.getModuleAtomEnergies(c, 0))
            log(abs(a.sum() - e) <= w["energy_tol"], f"{what}: atom energies sum to the energy to {abs(a.sum() - e):.1e}")


def _finish(d, lib, log, caps, platform, inst=None) -> int:
    bad = [i for i in log.items if not i["ok"]]
    st = os.stat(lib)
    with open(os.path.join(d, "check.json"), "w", encoding="utf-8") as fh:
        json.dump({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": not bad, "platform": platform, "library": lib, "library_bytes": st.st_size,
                   "library_mtime": int(st.st_mtime), "module": caps, "checks": log.items, "module_graph_instance": inst}, fh, indent=1, ensure_ascii=False)
    print(f"{len(log.items) - len(bad)} of {len(log.items)} checks passed; {os.path.join(d, 'check.json')}")
    return 1 if bad or not log.items else 0


def add_arguments(p: argparse.ArgumentParser) -> None:
    s = p.add_subparsers(dest="sub", required=True)
    q = s.add_parser("new", help="write a module template that builds and passes its own check")
    q.add_argument("name")
    q.add_argument("--dir", default=None, help="where (default ./NAME)")
    q.add_argument("--kind", default="bonds", choices=sorted(KINDS), help="bonds: terms listed in the config; particles: per-particle parameters and a table")
    q = s.add_parser("build", help="compile a module directory (CPU only)")
    q.add_argument("dir")
    q.add_argument("--archs", default=None, help='CUDA architectures, e.g. "75,120" (default 75,86,89,120)')
    q.add_argument("--prefix", default=None, help="conda environment with g++ and nvcc (default $OPENMM_DIR, then this Python's)")
    q.add_argument("--jobs", type=int, default=4)
    q = s.add_parser("check", help="compare the built module with reference.py in real OpenMM Contexts (needs a GPU)")
    q.add_argument("dir")
    q.add_argument("--platform", default="CUDA", choices=("CUDA", "CPU", "Reference"))
    q.add_argument("--precision", default="mixed", choices=("single", "mixed", "double"))


def run(args) -> int:
    try:
        if args.sub == "new":
            d = new(args.name, args.dir, args.kind)
            print(f"{d}: {', '.join(FILES)}\nnext: molink sdk build {d} && molink sdk check {d}")
            return 0
        if args.sub == "build":
            print(build(args.dir, args.archs, args.prefix, args.jobs))
            return 0
        return check(os.path.abspath(args.dir), args.platform, args.precision)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"molink sdk {args.sub}: {e}", file=sys.stderr)
        return 1
