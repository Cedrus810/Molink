"""JAXPBSA observer PoC 验收 A3:MOLINK 通路 vs JAXPBSA AsyncPBSAReporter 的同卡开销对照(设计稿 §4 A3;不设通过线)。

设置照 JAXPBSA scripts/online_overhead.py 的 S4 路径(只读导入它的常数与 _pilot):S4 溶剂化体系、ff14SB/tip3p、PME 1.0 nm、HBonds,
LangevinMiddle 298.15 K / 1 ps⁻¹ / 2 fs,CUDA 平台、默认属性;分析器参数 = pilot_coords_A(S4_dry 前 1000 帧)+ 默认网格;
先建 OpenMM Context 再建 reporter(online_overhead 的 --order openmm);max_pending 2、on_backlog error、on_violation flag;
两条通路都写 CSV(MOLINK 恒写;async 给 out_csv)。默认不开 MPS;给 --mps-percentage 时两条通路的 worker 用同一组
MPS 份额 / 优先级(daemon 由调用方先起好,同一 CUDA_MPS_PIPE_DIRECTORY),baseline 也在同一 daemon 下跑,
每次运行在计时前用 online_overhead._verify_mps_clients 核对 MD 与 worker 的 PID 都在 MPS client 列表里(2026-11-16 加)。
每次运行一个新子进程(online_overhead 陷阱 1)。变体:baseline(无 reporter)/ async / molink × 间隔 5000、25000。
3 次重复,每次重复的运行顺序轮转。计时:wall = sim.step(steps) 墙钟;drain_s = 之后 close 的墙钟(MD 计时外,单报);
ns_day = steps·dt / wall;total_ns_day 把 drain 也算进去。每次运行结果追加一行到 <out>.jsonl;已完成的 (rep, mode, interval) 跳过(可续跑)。

用法(仓库根目录;机器上要能 import openmm / jax / mdtraj):
  <python> experiments/2026-11-15_jaxpbsa_observer_acceptance/a3_overhead.py <out.jsonl> [--steps 100000] [--repeats 3]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
POC = HERE.parent / "2026-11-15_jaxpbsa_observer_poc"
R = Path("/home/ruigengji/JAXPBSA")
INTERVALS = (5000, 25000)


def _online_overhead():
    spec = importlib.util.spec_from_file_location("online_overhead", R / "scripts/online_overhead.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # 只有常数与函数定义,无副作用
    return mod


def worker(mode, interval, steps, rep, out, mps_pct=None, mps_pri=None):
    sys.path.insert(0, str(POC))
    sys.path.insert(0, str(R))
    import numpy as np
    import openmm as mm
    import openmm.app as app
    from openmm import unit
    oo = _online_overhead()
    pdb = app.PDBFile(str(R / "data/md/S4_solvated.pdb"))
    state0 = mm.XmlSerializer.deserialize((R / "data/md/S4_prod_final.xml").read_text())
    ff = app.ForceField("amber/ff14SB.xml", "amber/phosaa14SB.xml", "amber/tip3p_standard.xml")
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,
                             constraints=app.HBonds)
    pos = np.asarray(state0.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
    meta = json.loads((R / "data/prepared/S4_meta.json").read_text())
    n = int(meta["n_atoms"])
    solute_idx, lig, ref = np.arange(n), np.asarray(meta["ligand_idx"]), pos[:n]
    tag = f"r{rep}_{mode}_{interval}"
    work = Path(out).parent / "a3_work" / tag
    work.mkdir(parents=True, exist_ok=True)

    integrator = mm.LangevinMiddleIntegrator(oo.T_K, oo.FRICTION / unit.picosecond, oo.DT_PS * unit.picoseconds)
    sim = app.Simulation(pdb.topology, system, integrator, mm.Platform.getPlatformByName("CUDA"))
    sim.context.setState(state0)
    reporter, t_build = None, 0.0
    if mode != "baseline":
        pilot = oo._pilot()
        t0 = time.perf_counter()
        if mode == "async":
            from jaxpbsa.online_async import AsyncPBSAReporter
            reporter = AsyncPBSAReporter.from_system(
                system, pdb.topology, solute_idx, lig, ref, interval_steps=interval,
                analyzer_kwargs=dict(pilot_coords_A=pilot), max_pending=2,
                out_csv=str(work / "async.csv"), close_timeout=3600,
                mps_thread_percentage=mps_pct, mps_priority=mps_pri)
        else:
            from molink_poc.jaxpbsa_entry import write_instance_files
            from molink_poc.manifest_check import load_manifest
            from molink_poc.runtime import ObserverReporter
            cfg = write_instance_files(system, pdb.topology, solute_idx, lig, ref, work / "files",
                                       analyzer_kwargs=dict(pilot_coords_A=pilot))
            inst = {"interval_steps": interval, "max_pending": 2, "on_backlog": "error", "on_violation": "flag",
                    "atoms": {"indices": [int(i) for i in solute_idx]},
                    "outputs": {"records": {"path": str(work / "molink.csv")}}, "module": {"config": cfg}}
            reporter = ObserverReporter(load_manifest(POC / "manifests/jaxpbsa_observer.yaml"), instance=inst,
                                        close_timeout=3600,
                                        mps_thread_percentage=mps_pct, mps_priority=mps_pri)
        t_build = time.perf_counter() - t0
        sim.reporters.append(reporter)
    sim.context.getState(getEnergy=True)  # GPU 初始化放在计时外(同 online_overhead 的 MPS 分支做法)
    if mps_pct is not None or mps_pri is not None:
        pids = {os.getpid()}
        if reporter is not None:
            pids.add(reporter._process.pid if mode == "async" else reporter.worker_pid)
        oo._verify_mps_clients(pids)  # 计时外;不在 client 列表就报错退出,不写结果
    t0 = time.perf_counter()
    sim.step(steps)
    wall = time.perf_counter() - t0
    t0 = time.perf_counter()
    if reporter is not None:
        reporter.close(timeout=3600)
    drain = time.perf_counter() - t0
    dt = oo.DT_PS
    row = {"rep": rep, "mode": mode, "interval": interval, "steps": steps, "wall_s": wall, "drain_s": drain,
           "ns_day": steps * dt / 1000 / wall * 86400, "total_ns_day": steps * dt / 1000 / (wall + drain) * 86400,
           "t_step_us": wall / steps * 1e6, "reporter_build_s": t_build,
           "n_submitted": getattr(reporter, "n_submitted", 0), "n_reports": getattr(reporter, "n_reports", 0),
           "n_skipped": getattr(reporter, "n_skipped", 0), "n_flagged": getattr(reporter, "n_flagged", 0),
           "max_latency_s": getattr(reporter, "max_latency_s", 0.0),
           "submit_s": getattr(reporter, "total_submit_s", 0.0),
           "warmup_s": getattr(reporter, "warmup_time_s", None),
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename,
           "mps_percentage": mps_pct, "mps_priority": mps_pri,
           "mps_pipe": os.environ.get("CUDA_MPS_PIPE_DIRECTORY")}
    with open(out, "a") as h:
        h.write(json.dumps(row) + "\n")
    print("RESULT", json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--intervals", default=",".join(map(str, INTERVALS)))
    ap.add_argument("--worker", nargs=3, metavar=("MODE", "INTERVAL", "REP"))
    ap.add_argument("--mps-percentage", type=int, choices=range(1, 101), metavar="1..100")
    ap.add_argument("--mps-priority", type=int, choices=[0, 1])
    a = ap.parse_args()
    if a.mps_percentage is not None and a.mps_priority is None:
        a.mps_priority = 1  # 同 online_overhead
    mps_args = (["--mps-percentage", str(a.mps_percentage)] if a.mps_percentage is not None else []) \
        + (["--mps-priority", str(a.mps_priority)] if a.mps_priority is not None else [])
    if a.worker:
        worker(a.worker[0], int(a.worker[1]), a.steps, int(a.worker[2]), a.out, a.mps_percentage, a.mps_priority)
        return
    done = set()
    if Path(a.out).exists():
        for line in Path(a.out).read_text().splitlines():
            r = json.loads(line)
            done.add((r["rep"], r["mode"], r["interval"], r["steps"]))
    variants = [("baseline", 0)] + [(m, int(i)) for i in a.intervals.split(",") for m in ("async", "molink")]
    failed = False
    for rep in range(a.repeats):
        order = variants[rep % len(variants):] + variants[:rep % len(variants)]
        for mode, interval in order:
            if (rep, mode, interval, a.steps) in done:
                print(f"skip r{rep} {mode} {interval}", flush=True)
                continue
            r = subprocess.run([sys.executable, __file__, a.out, "--steps", str(a.steps),
                                "--worker", mode, str(interval), str(rep)] + mps_args)
            if r.returncode:
                failed = True
                print(f"FAILED r{rep} {mode} {interval} exit {r.returncode}", file=sys.stderr, flush=True)
    print("A3 ALL DONE", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
