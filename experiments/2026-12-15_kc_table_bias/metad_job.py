"""本地 MetaD 作业:可更新表偏置接进 MOLINK SegmentRunner(local_tables,2026-12-15)。

用户 2026-12-15:"我们现在任务就是大开发 往前快速推"。PLAN_2026-12-03 §2 第 2 条:选一个实际作业接入可更新表偏置,
验收新表何时生效、续跑能否恢复相同表和偏置状态;首个作业用融合 / 不融合 / OpenMM 原生都能等价表达的配置。

作业:PTP1B closed(equil_state.xml,同 experiments/2026-12-15_kc_full_job),2D 表 T(d181phi, d181psi),37 × 37 周期网格
[−π, π];每个段边界(500 步)在当前 (φ, ψ) 加一个周期高斯山丘(高 1.2 kJ/mol,宽 0.35 rad,无回火),
LocalTables → CommitTarget.set_table 提交,新表管 (b, b + 500];每 10 段一个 checkpoint(表与山丘网格进 tables_<step>.npz)。
这里的山丘规则只是演示用的本地方法(方法代码属于使用者,不是 PLUMED METAD 的全部语义:没有回火、没有 lag-1 时序)。
三臂:
  kct   KERNELCRAFT 表偏置(cv_torsion_table_bias)经 MOLINKForce 运行期表:提交 = 宿主样条拟合(table_spline,
        与 OpenMM SplineFitter 逐位相同)+ setTableValues + updateParametersInContext
  omm   OpenMM 原生 CustomCVForce + Continuous2DFunction:提交 = setFunctionParameters + updateParametersInContext
  base  无偏置(runner、读数相同,不提交)
--resume-at K:先跑到 K 步(checkpoint),再新建进程状态从 checkpoint 续跑到 --steps(同一个 run 目录),用来和一口气
跑完的 colvar / 最终表比较(DeterministicForces = true)。
阶段计时写 <out>/timing.json:run 墙钟、稳态每步、每次提交的耗时(拟合 / 上传分开)。
"""
import argparse
import json
import math
import os
import sys
import time

T0 = time.time()
import numpy as np  # noqa: E402

MOLINK = "/home/ruigengji/molink"
sys.path.insert(0, os.path.join(MOLINK, "compiler"))
sys.path.insert(0, MOLINK)
sys.path.insert(0, os.path.join(MOLINK, "experiments/2026-12-15_kc_full_job"))
SHAPE = [37, 37]
GRID = np.linspace(-math.pi, math.pi, SHAPE[0])
HEIGHT, SIGMA = 1.2, 0.35


class Hills:
    def __init__(self):
        self.V, self.n = np.zeros((SHAPE[1], SHAPE[0])), 0

    def tables(self, step, cv):
        X, Y = np.meshgrid(GRID, GRID)
        dx = (X - cv[0] + math.pi) % (2 * math.pi) - math.pi
        dy = (Y - cv[1] + math.pi) % (2 * math.pi) - math.pi
        V = self.V + HEIGHT * np.exp(-0.5 * ((dx / SIGMA) ** 2 + (dy / SIGMA) ** 2))
        V[:, -1] = V[:, 0]
        V[-1, :] = V[0, :]
        self.V, self.n = V, self.n + 1
        return {"bias": V.ravel()}

    def state(self):
        return {"V": self.V, "n": self.n}

    def load(self, st):
        self.V, self.n = np.array(st["V"]), int(st["n"])


class Target:
    def __init__(self, arm, force, timing):
        self.arm, self.force, self.timing = arm, force, timing
        self.tables = {} if arm == "base" else {"bias": np.zeros(SHAPE[0] * SHAPE[1])}

    def parameters(self, context):
        return {}

    def set_parameters(self, context, values):
        pass

    def set_table(self, context, name, values):
        from kernelcraft.runtime import table_spline as ts
        v = np.array(values, dtype=np.float64)
        t = time.perf_counter()
        if self.arm == "kct":
            c = ts.coefficients(v, SHAPE)
            t1 = time.perf_counter()
            self.force.setTableValues(0, c)
        else:
            t1 = time.perf_counter()
            self.force.getTabulatedFunction(0).setFunctionParameters(SHAPE[0], SHAPE[1], list(v), -math.pi, math.pi,
                                                                     -math.pi, math.pi)
        self.force.updateParametersInContext(context)
        t2 = time.perf_counter()
        self.timing["fit_ms"].append((t1 - t) * 1e3)
        self.timing["upload_ms"].append((t2 - t1) * 1e3)
        self.tables[name] = v


class Ident:
    def __init__(self, arm):
        self.arm = arm

    def identity_sections(self):
        return {"cvs": ["d181phi", "d181psi"], "biases": {"kind": "local_metad_demo", "arm": self.arm,
                                                          "grid": SHAPE, "height": HEIGHT, "sigma": SIGMA}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["kct", "omm", "base"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--module", required=True)
    ap.add_argument("--molink-build", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--resume-at", type=int, default=0)
    ap.add_argument("--segment", type=int, default=500)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import full_job as fj
    import openmm as mm
    import openmm.unit as u
    from kernelcraft.runtime import force_region
    from kernelcraft.runtime import table_spline as ts
    from molink.runtime.segment import SegmentRunner
    mf = fj.load_molinkforce(a.molink_build)
    t_import = time.time() - T0
    mm_, u_, make_system, state0, rows, _ro, s0, box, n, t_setup = fj.setup(a, log)
    ro = fj.C2Readout(rows[1:3])
    at_phi, at_psi = rows[1][1], rows[2][1]
    timing = {"arm": a.arm, "host": os.uname().nodename, "import_s": t_import, "setup_s": t_setup,
              "fit_ms": [], "upload_ms": []}
    t = time.time()
    plan = None
    if a.arm == "kct":
        op = {"name": "metad", "type": "cv_torsion_table_bias", "kind": "force_provider",
              "params": {"atoms": {"indices": list(at_phi)}, "atoms2": {"indices": list(at_psi)}, "nx": SHAPE[0],
                         "ny": SHAPE[1], "table": "bias"},
              "inputs": [{"buffer": "positions", "epoch": "t"}],
              "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
        spec, _g = fj.kc_spec(rows[:1], s0[:1], n, box)
        spec["operators"], spec["contract"]["operators_declared"] = [op], ["metad"]
        region = force_region.export(spec, fuse=False)
        plan = os.path.join(a.out, "plan.txt")
        force_region.write_module_plan(region, plan)
        force_region.register_commit_check(a.module)

    def make_force():  # 每个 Context 一个新 Force(一个 Force 不能属于两个 System)
        if a.arm == "kct":
            f = mf.MOLINKForce("abi.module")
            f.setModuleLibrary(a.module)
            f.setModuleConfig(json.dumps({"plan_file": plan}))
            f.addTable("bias", [ts.n_coefficients(SHAPE)])
            f.setTableValues(0, np.zeros(ts.n_coefficients(SHAPE)))
            return f
        if a.arm == "omm":
            f = mm.CustomCVForce("tab(phi, psi)")
            for nm, at in (("phi", at_phi), ("psi", at_psi)):
                tt = mm.CustomTorsionForce("theta")
                tt.addTorsion(*at, [])
                tt.setUsesPeriodicBoundaryConditions(True)
                f.addCollectiveVariable(nm, tt)
            f.addTabulatedFunction("tab", mm.Continuous2DFunction(SHAPE[0], SHAPE[1], [0.0] * (SHAPE[0] * SHAPE[1]),
                                                                  -math.pi, math.pi, -math.pi, math.pi, True))
            return f
        return None
    timing["plan_s"] = time.time() - t

    def build():
        s = make_system()
        force = make_force()
        if force is not None:
            s.addForce(force)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(fj.SEED)
        c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"),
                       {"Precision": "mixed", "DeterministicForces": "true"})
        c.setState(state0)
        c.setStepCount(0)
        c.setTime(0.0)
        return c, force

    class Runner(SegmentRunner):
        stamps = []

        def _boundary(self, step):
            Runner.stamps.append((step, time.time()))
            super()._boundary(step)

    run_dir = a.run_dir or os.path.join(a.out, "run")
    legs = [a.resume_at, a.steps] if a.resume_at else [a.steps]
    tgt = None
    for k, total in enumerate(legs):
        t = time.time()
        ctx, force = build()
        timing.setdefault("context_s", []).append(time.time() - t)
        tgt = Target(a.arm, force, timing)
        runner = Runner(ctx, tgt, ro, Ident(a.arm), a.segment, run_dir, run_id=f"metad-{a.arm}",
                        checkpoint_every=a.checkpoint_every, local_tables=Hills() if a.arm != "base" else None, log=log)
        t = time.time()
        runner.run(total)
        timing.setdefault("run_s", []).append(time.time() - t)
        del runner, ctx
    seg = np.diff([s[1] for s in Runner.stamps])
    timing["steady_us_per_step"] = float(np.median(seg[1:])) / a.segment * 1e6 if len(seg) > 1 else None
    for k in ("fit_ms", "upload_ms"):
        v = timing[k]
        timing[k + "_median"] = float(np.median(v)) if v else None
    timing["commits"] = len(timing["fit_ms"])
    if tgt is not None and tgt.tables:
        np.save(os.path.join(a.out, "final_table.npy"), tgt.tables["bias"])
    timing["process_to_end_s"] = time.time() - T0
    json.dump(timing, open(os.path.join(a.out, "timing.json"), "w"), indent=1)
    log(f"{a.arm}: run {sum(timing['run_s']):.2f} s, steady {timing['steady_us_per_step']:.1f} µs/step, commits "
        f"{timing['commits']}, fit {timing['fit_ms_median']} ms, upload {timing['upload_ms_median']} ms")


if __name__ == "__main__":
    main()
