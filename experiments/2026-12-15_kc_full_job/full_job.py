"""论文 TODO[2c]:KERNELCRAFT 编译区域对完整采样作业的贡献(融合 / 不融合 / OpenMM 原生,外加无偏置 base)。

用户 2026-12-15:"好了 看看我们 项目做到那里了 继续做吧"。清单出处 docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §5 最后一行、
docs/HANDOFF_2026-11-30.md "下一轮" 第 3 条:固定 System、初态、CV、bias、更新和 checkpoint 频率,多个独立 Context 交错三臂,
分开记录编译、启动、积分和作业总墙钟;三臂对拍确认等价。

作业(每臂相同):
  体系   openmm-ES experiments/2026-11-22_ptp1b_system/closed(48,652 原子,8 nm 正交盒,NVT),初态 = equil_state.xml
         (1 ns 平衡后的位置、速度、盒),LangevinMiddle 300 K、1/ps、2 fs、固定种子,CUDA mixed。
  CV     PTP1B C2 的 20 个(8 个二面角 + 12 个 cos / sin),定义取 experiments/2026-11-23_md2_torsion/ptp1b_20261123T175232/
         cvs.json(openmm-ES layer_C2 用它自己的解析器解出的原子,12-08 起 layer_C2.yaml 已不在)。
  偏置   谐振 ½κ(s − at)²,κ 照 C2(= 1);二面角的差按周期折回。20 个中心 at 都是 Context 全局参数 at_<cv>。
  更新   拉伸(steered)日程:中心从初态的 CV 值线性移到 C2 的中心(二面角走短弧),每个段边界提交一次(20 个参数,
         LocalSchedule → CommitTarget.set_parameters → Context.setParameter)。日程长度 = 本次作业总步数。
  runner MOLINK SegmentRunner:段长 --segment 步,每段边界读 20 个 CV 写 colvar.dat;每 --checkpoint-every 段一个 checkpoint
         (默认异步写)。KERNELCRAFT 臂登记模块的提交前检查(设备守卫标志)。
四臂:base(无偏置,runner、读数一样)、kcf(KERNELCRAFT 融合,cost.select 用本机标定)、kcu(不融合)、
      omm(OpenMM 原生:CustomTorsionForce(周期折回)+ 每个 cos / sin 一个 CustomCVForce,全局参数同名)。

--mode check:四个实现放进一个 mixed Context 的不同 force group(kcf 1、kcu 2、omm 3),参照 = omm 在 double Context;
  在 (a) 初态 + 日程中点的中心、(b) 初态 + 终点中心、(c) 再走 1000 步(终点中心) 三处比能量和力。判据沿用 M-D 第一段
  (用户 2026-11-20 同意):|dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F‖,max|dF| ≤ 2 × |F_omm,mixed − F_omm,double|。另核对 runner 读数
  (numpy 算的 CV)与 OpenMM CustomTorsionForce theta 一致。首次运行时顺带做 KERNELCRAFT 标定(写 --calib-dir)。
--mode job --arm X:一个全新进程跑一臂完整作业,阶段计时写 <out>/timing.json。交错与重复由 run_*.sh 负责。

阶段计时:import、读体系与初态、计划(标定载入 + export + 写计划)、建 Context、runner.run 总墙钟(含 checkpoint、读数、
提交);每个段边界的时间戳(第 1 段含首次力评估的启动,稳态取其余各段)。进程总墙钟由启动脚本在进程外量。
"""
import argparse
import copy
import json
import math
import os
import sys
import time

T_START = time.time()
import numpy as np  # noqa: E402

MOLINK = "/home/ruigengji/molink"
SYSDIR = "/home/ruigengji/openmm-ES/experiments/2026-11-22_ptp1b_system/closed"
CVS_JSON = os.path.join(MOLINK, "experiments/2026-11-23_md2_torsion/ptp1b_20261123T175232/cvs.json")
for _p in (MOLINK, os.path.join(MOLINK, "compiler")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TWO_PI = 2.0 * math.pi
SEED = 20261215


def wrap(d):
    return d - TWO_PI * math.floor((d + math.pi) / TWO_PI)


def gname(cv):
    return f"at_{cv}"


# ---------------------------------------------------------------- CV 读数(numpy,float64)
class C2Readout:
    """20 个 CV:二面角 φ(OpenMM CustomTorsionForce theta 的约定),cos / sin 项 s = c·f(n(φ − x0))。盒为正交或约化三斜。"""

    def __init__(self, rows):
        self.rows = rows
        self.cv_names = [r[0] for r in rows]
        self.cv_units = ["rad" if r[2] == "none" else "1" for r in rows]
        self.idx = np.array([r[1] for r in rows], dtype=np.int64)  # (20, 4)

    @staticmethod
    def _min_image(d, bv):
        # OpenMM 约化盒:先 c、再 b、最后 a
        for k in (2, 1, 0):
            d = d - np.outer(np.round(d[:, k] / bv[k][k]), bv[k])
        return d

    def phis(self, pos, bv):
        x = pos[self.idx]  # (20, 4, 3)
        b0 = self._min_image(x[:, 1] - x[:, 0], bv)
        b1 = self._min_image(x[:, 2] - x[:, 1], bv)
        b2 = self._min_image(x[:, 3] - x[:, 2], bv)
        n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
        y = np.linalg.norm(b1, axis=1) * np.einsum("ij,ij->i", b0, n2)
        return np.arctan2(y, np.einsum("ij,ij->i", n1, n2))

    def values_from_positions(self, pos, bv):
        phi = self.phis(pos, bv)
        out = []
        for r, p in zip(self.rows, phi):
            _nm, _at, f, n, x0, c = r[:6]
            out.append(float(p) if f == "none" else float(c * (math.cos if f == "cos" else math.sin)(n * (p - x0))))
        return out

    def values_from_state(self, state):
        import openmm.unit as u
        pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        bv = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        return self.values_from_positions(np.asarray(pos), bv)


class Steer:
    """LocalSchedule:中心从 s0 线性移到 target(二面角走短弧),每个边界都给出全部 20 个值。"""

    def __init__(self, rows, s0, total_steps):
        self.names = [gname(r[0]) for r in rows]
        self.start = list(s0)
        self.delta = [wrap(r[7] - a) if r[2] == "none" else r[7] - a for r, a in zip(rows, s0)]
        self.total = int(total_steps)

    def at(self, step):
        f = min(max(step / self.total, 0.0), 1.0)
        return {g: a + f * d for g, a, d in zip(self.names, self.start, self.delta)}

    def values(self, step):
        return self.at(step)


class Target:
    """CommitTarget:全局参数 at_<cv>(base 臂没有参数)。"""

    def __init__(self, names):
        self.names = list(names)

    def parameters(self, context):
        return {g: context.getParameter(g) for g in self.names}

    def set_parameters(self, context, values):
        for g, v in values.items():
            context.setParameter(g, v)


class NullSchedule:
    def values(self, step):
        return {}


class Ident:
    def __init__(self, rows, arm, plan_info):
        self.rows, self.arm, self.plan_info = rows, arm, plan_info

    def identity_sections(self):
        return {"cvs": [list(map(lambda v: list(v) if isinstance(v, tuple) else v, r[:7])) for r in self.rows],
                "biases": {"kind": "harmonic_steer", "arm": self.arm, "plan": self.plan_info}}


# ---------------------------------------------------------------- 体系与力
def load_rows():
    rows = json.load(open(CVS_JSON))
    return [(r[0], tuple(int(i) for i in r[1]), r[2], int(r[3]), float(r[4]), float(r[5]), float(r[6]), float(r[7]))
            for r in rows]


def load_molinkforce(build):
    import openmm as mm
    mm.Platform.loadPluginsFromDirectory(os.path.join(build, "plugins"))
    py = os.path.join(build, "python")
    if py not in sys.path:
        sys.path.insert(0, py)
    import molinkforce
    return molinkforce


def kc_spec(rows, s0, n, box):
    ops = [{"name": nm, "type": "cv_torsion_bias", "kind": "force_provider",
            "params": {"atoms": {"indices": list(at4)}, "func": f, "n": nn, "x0": x0, "c": cc, "k": k, "at": a0},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
           for (nm, at4, f, nn, x0, cc, k, _c), a0 in zip(rows, s0)]
    spec = {"schema_version": "0", "run_identity": {"run_id": "ptp1b-c2-steer"},
            "system": {"n_particles": n, "pbc": True, "box": box, "topology": {"bonds": [], "exclusions": "1-2"},
                       "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
            "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                         "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
            "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
            "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes", "write_counts")},
                          "determinism_level": "run_to_run"},
            "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                           "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                           "compare_intermediates": True}}
    gmap = {f"{r[0]}.at": gname(r[0]) for r in rows}
    return spec, gmap


def kc_force(mf, region, plan_path, module, group=None):
    from kernelcraft.runtime import force_region
    force_region.write_module_plan(region, plan_path)
    f = mf.MOLINKForce("abi.module")
    f.setModuleLibrary(module)
    f.setModuleConfig(json.dumps({"plan_file": plan_path}))
    for k, g in enumerate(region["globals"]):
        f.addGlobalParameter(g, next(q["default"] for q in region["params"] if q["global"] == k))
    if group is not None:
        f.setForceGroup(group)
    return [f]


def omm_forces(rows, s0, group=None):
    import openmm as mm
    out = []
    for (nm, at4, f, nn, x0, cc, k, _c), a0 in zip(rows, s0):
        g = gname(nm)
        if f == "none":
            fr = mm.CustomTorsionForce(f"0.5*{k!r}*dp^2; dp=theta-{g}-6.283185307179586*"
                                       f"floor((theta-{g}+3.141592653589793)/6.283185307179586)")
            fr.addGlobalParameter(g, a0)
            fr.addTorsion(*at4, [])
            fr.setUsesPeriodicBoundaryConditions(True)
        else:
            inner = mm.CustomTorsionForce("theta")
            inner.addTorsion(*at4, [])
            inner.setUsesPeriodicBoundaryConditions(True)
            fr = mm.CustomCVForce(f"0.5*{k!r}*({cc!r}*{f}({nn}*(phi-({x0!r})))-{g})^2")
            fr.addGlobalParameter(g, a0)
            fr.addCollectiveVariable("phi", inner)
        if group is not None:
            fr.setForceGroup(group)
        out.append(fr)
    return out


def setup(a, log):
    """读体系 + 初态;返回 (mm, u, make_system, state0, rows, s0, box, n)。"""
    import openmm as mm
    import openmm.unit as u
    t = time.time()
    xml = open(os.path.join(SYSDIR, "system.xml")).read()
    state0 = mm.XmlSerializer.deserialize(open(os.path.join(SYSDIR, "equil_state.xml")).read())
    make_system = lambda: mm.XmlSerializer.deserialize(xml)  # noqa: E731
    rows = load_rows()
    ro = C2Readout(rows)
    pos = np.asarray(state0.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    bv = np.array(state0.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    s0 = ro.values_from_positions(pos, bv)
    box = [float(bv[0][0]), float(bv[1][1]), float(bv[2][2])]
    log(f"setup {time.time() - t:.2f} s: {pos.shape[0]} atoms, box {box}, {len(rows)} CVs "
        f"({sum(r[2] == 'none' for r in rows)} torsions)")
    return mm, u, make_system, state0, rows, ro, s0, box, pos.shape[0], time.time() - t


def make_context(mm, u, make_system, state0, forces, precision="mixed"):
    s = make_system()
    for fr in forces:
        s.addForce(fr)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(SEED)
    c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    c.setState(state0)
    c.setStepCount(0)
    c.setTime(0.0)
    return c


def build_regions(rows, s0, n, box, which, calib_dir, log):
    """which ⊂ {kcf, kcu};返回 ({tag: region}, info)。"""
    from kernelcraft.analysis import calib_cache
    from kernelcraft.backends.cuda import binding_table as bt
    from kernelcraft.runtime import force_region
    info, regions = {}, {}
    spec, gmap = kc_spec(rows, s0, n, box)
    consts = None
    if "kcf" in which:
        t = time.time()
        consts, cinfo = calib_cache.load_or_calibrate(bt.load(), calib_dir, log=log)
        info["calib_s"], info["calib_action"] = time.time() - t, cinfo["action"]
    for tag in which:
        t = time.time()
        r = force_region.export(copy.deepcopy(spec), fuse=(tag == "kcf"), cost_consts=consts if tag == "kcf" else None,
                                globals_map=gmap)
        info[f"export_{tag}_s"] = time.time() - t
        info[f"launches_{tag}"] = len(r["launches"])
        info[f"kernels_{tag}"] = r["explain"]["kernels_per_region"]
        regions[tag] = r
        log(f"{tag}: export {info[f'export_{tag}_s']:.3f} s, launches {len(r['launches'])}, "
            f"kernels {r['explain']['kernels_per_region']}, globals {len(r['globals'])}")
    return regions, info


# ---------------------------------------------------------------- check
def mode_check(a, log, mf):
    mm, u, make_system, state0, rows, ro, s0, box, n, _ = setup(a, log)
    regions, info = build_regions(rows, s0, n, box, ["kcf", "kcu"], a.calib_dir, log)
    from kernelcraft.runtime import force_region
    force_region.register_commit_check(a.module)
    from molink.runtime import commit_checks

    # 读数核对:一个 CustomCVForce 收 20 个 theta(能量 0),放 group 30
    probe = mm.CustomCVForce("0")
    for k, r in enumerate(rows):
        t = mm.CustomTorsionForce("theta")
        t.addTorsion(*r[1], [])
        t.setUsesPeriodicBoundaryConditions(True)
        probe.addCollectiveVariable(f"t{k}", t)
    probe.setForceGroup(30)
    forces = (kc_force(mf, regions["kcf"], os.path.join(a.out, "plan_kcf.txt"), a.module, 1)
              + kc_force(mf, regions["kcu"], os.path.join(a.out, "plan_kcu.txt"), a.module, 2)
              + omm_forces(rows, s0, 3) + [probe])
    c_mix = make_context(mm, u, make_system, state0, forces)
    c_dbl = make_context(mm, u, make_system, state0, omm_forces(rows, s0, 3), "double")
    steer = Steer(rows, s0, a.steps)
    names = {1: "kcf", 2: "kcu", 3: "omm"}
    results, ok_all = [], True

    def evaluate(label):
        nonlocal ok_all
        st = c_mix.getState(getPositions=True)
        c_dbl.setPositions(st.getPositions())
        c_dbl.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
        pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        ref = c_dbl.getState(getEnergy=True, getForces=True, groups={3})
        e_ref = ref.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f_ref = np.asarray(ref.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        out = {}
        for g in (1, 2, 3):
            s = c_mix.getState(getEnergy=True, getForces=True, groups={g})
            out[g] = (s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                      np.asarray(s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        noise = 2.0 * float(np.abs(out[3][1] - f_ref).max())
        ebound = math.sqrt(3) * 2.0 ** -24 * float(np.abs(pos).max()) * float(np.linalg.norm(f_ref, axis=1).sum())
        commit_checks.run()
        # 读数:numpy vs OpenMM theta
        theta = np.array(probe.getCollectiveVariableValues(c_mix))
        bv = np.array(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        dphi = float(np.abs([wrap(x) for x in (ro.phis(pos, bv) - theta)]).max())
        for g in (1, 2, 3):
            de = abs(out[g][0] - e_ref)
            df = float(np.abs(out[g][1] - f_ref).max())
            ok = de <= ebound and (df <= noise or g == 3)
            ok_all &= ok
            rec = {"case": label, "impl": names[g], "E": out[g][0], "E_ref_double": e_ref, "dE": de, "E_bound": ebound,
                   "max_dF": df, "F_noise2": noise, "max_F": float(np.abs(f_ref).max()), "pass": bool(ok)}
            results.append(rec)
            log(f"{label:>14} {names[g]}: E {out[g][0]:.10f} (ref {e_ref:.10f})  dE/bound {de / max(ebound, 1e-300):.3g}  "
                f"dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")
        log(f"{label:>14} readout: max|φ_numpy − θ_OpenMM| = {dphi:.3g} rad")
        results.append({"case": label, "readout_max_dphi": dphi})
        ok_all &= dphi < 1e-5  # float 坐标下 θ 的舍入远小于此;只防约定 / 符号错

    def set_centers(step):
        for g, v in steer.at(step).items():
            c_mix.setParameter(g, v)
            c_dbl.setParameter(g, v)

    # 初始中心 = 初态 CV 值,偏置能量与力恰为 0,所以第一处直接用日程中点的中心
    set_centers(a.steps // 2)
    evaluate("initial_mid")
    set_centers(a.steps)
    evaluate("initial_end")
    c_mix.getIntegrator().step(1000)
    evaluate("1000_steps_end")
    json.dump({"ok": bool(ok_all), "results": results, "plan_info": info,
               "s0": s0, "targets": [r[7] for r in rows]},
              open(os.path.join(a.out, "check.json"), "w"), indent=1)
    log(f"check {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


# ---------------------------------------------------------------- job
def mode_job(a, log, mf, t_import):
    from molink.runtime.segment import SegmentRunner

    class Runner(SegmentRunner):
        """只为记每个段边界的时间戳(不改行为)。"""
        stamps = []

        def _boundary(self, step):
            Runner.stamps.append((step, time.time()))
            super()._boundary(step)

    timing = {"arm": a.arm, "import_s": t_import, "host": os.uname().nodename}
    mm, u, make_system, state0, rows, ro, s0, box, n, timing["setup_s"] = setup(a, log)
    t = time.time()
    if a.arm in ("kcf", "kcu"):
        regions, info = build_regions(rows, s0, n, box, [a.arm], a.calib_dir, log)
        from kernelcraft.runtime import force_region
        forces = kc_force(mf, regions[a.arm], os.path.join(a.out, f"plan_{a.arm}.txt"), a.module)
        force_region.register_commit_check(a.module)
        timing.update(info)
    elif a.arm == "omm":
        forces, info = omm_forces(rows, s0), {}
    else:
        forces, info = [], {}
    timing["plan_s"] = time.time() - t
    t = time.time()
    ctx = make_context(mm, u, make_system, state0, forces)
    timing["context_s"] = time.time() - t
    biased = a.arm != "base"
    target = Target([gname(r[0]) for r in rows] if biased else [])
    sched = Steer(rows, s0, a.steps) if biased else NullSchedule()
    runner = Runner(ctx, target, ro, Ident(rows, a.arm, {k: v for k, v in info.items() if not k.endswith("_s")}),
                    a.segment, a.run_dir or os.path.join(a.out, "run"), run_id=f"c2steer-{a.arm}",
                    checkpoint_every=a.checkpoint_every, local_schedule=sched, log=log)
    t = time.time()
    runner.run(a.steps)
    t_run_end = time.time()
    timing["run_s"] = t_run_end - t
    st = Runner.stamps
    seg = np.diff([t] + [s[1] for s in st])
    timing["first_segment_s"] = float(seg[0])
    rest = seg[1:]
    timing["steady_segment_median_s"] = float(np.median(rest)) if len(rest) else None
    timing["steady_us_per_step"] = float(np.median(rest)) / a.segment * 1e6 if len(rest) else None
    timing["segment_s"] = [float(x) for x in seg]
    timing["after_last_boundary_s"] = t_run_end - st[-1][1] if st else None  # 最后一个 checkpoint 落盘
    timing["steps"], timing["segment"], timing["checkpoint_every"] = a.steps, a.segment, a.checkpoint_every
    timing["ns_per_day_run"] = a.steps * 0.002e-3 / timing["run_s"] * 86400
    timing["process_to_end_s"] = time.time() - T_START
    json.dump(timing, open(os.path.join(a.out, "timing.json"), "w"), indent=1)
    log(f"{a.arm}: run {timing['run_s']:.2f} s ({timing['ns_per_day_run']:.1f} ns/day), steady "
        f"{timing['steady_us_per_step']:.1f} µs/step, first segment {timing['first_segment_s']:.3f} s, "
        f"plan {timing['plan_s']:.3f} s, context {timing['context_s']:.2f} s")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "job"], required=True)
    ap.add_argument("--arm", choices=["base", "kcf", "kcu", "omm"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True, help="libkernelcraft_module.so(ABI 14)")
    ap.add_argument("--molink-build", required=True, help="MOLINKForce 构建目录(含 python/、plugins/)")
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--segment", type=int, default=500)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--run-dir", help="SegmentRunner 输出目录(checkpoint、colvar);默认 <out>/run。fulda 上放本地盘,"
                                      "NFS 写约 5 MB/s,8 MB 的 checkpoint 会拖慢作业")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    t = time.time()
    import openmm  # noqa: F401
    mf = load_molinkforce(a.molink_build)
    if a.mode == "check" or a.arm in ("kcf", "kcu"):
        import kernelcraft.runtime.force_region  # noqa: F401
    import molink.runtime.segment  # noqa: F401
    t_import = time.time() - t
    if a.mode == "check":
        return mode_check(a, log, mf)
    if a.arm is None:
        ap.error("--mode job needs --arm")
    return mode_job(a, log, mf, t_import)


if __name__ == "__main__":
    sys.exit(main())
