"""H1-6 端到端(docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md):JAXPBSA 准入 → 登记 → `molink run` → 退出 → 再跑被拒。

1. 准入 + 登记:声明 molink/observer/manifests/jaxpbsa_hir_declaration.json,config = 本次实例的 module.config
   (与运行时完全同一份),体系 = HamiltonianIR 语料 S4 溶质;登记目录 = 本实验目录 registry/(不碰仓根)。
2. 运行 A:实例带 admission 块 → `molink run`(子进程,s4_driver,1000 步、每 500 步一帧)。
3. 运行 B:同一实例去掉 admission 块(observer 现有路径)→ 同样跑;A、B 的分析列 + step + flag 逐位比较。
4. retire;运行 C:带 admission 块 → 应退出码 2、HI-PLG-008,不写结果文件。
输出:out/e2e/,汇总 out/e2e/summary.json。用法:openmm_dev/bin/python e2e_s4.py
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HIR = ROOT / "physics" / "hamiltonianir"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HIR / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-15_jaxpbsa_observer_acceptance"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import a2_s4  # noqa: E402
from hamiltonianir.hir.schema import PhysicalSystemDoc  # noqa: E402
from hamiltonianir.importers.openmm_system import import_openmm_system  # noqa: E402
from hamiltonianir.plugins import admit_plugin, parse_declaration, register, retire  # noqa: E402

PY = sys.executable
MANIFEST = ROOT / "molink/observer/manifests/jaxpbsa_observer.yaml"
DECL = ROOT / "molink/observer/manifests/jaxpbsa_hir_declaration.json"
S4 = HIR / "tests/corpus/external/jaxpbsa_s4"
OUT = HERE / "out" / "e2e"
REG = HERE / "registry"
TIMING_COLS = {"collected_at_step", "analysis_s", "queue_wait_s", "latency_s"}


def config():
    inst = HERE / "inst"
    return {"system_xml": str(inst / "system.xml"), "topology_pdb": str(inst / "topology.pdb"),
            "solute_idx": str(inst / "solute_idx.npy"), "ligand_local_idx": str(inst / "ligand_local_idx.npy"),
            "ref_coords": str(inst / "ref_coords.npy"), "analyzer_kwargs": dict(a2_s4.KW)}


def instance(name, admission):
    inst = {"interval_steps": 500, "max_pending": 2, "on_backlog": "error",
            "atoms": {"indices_file": str(HERE / "inst" / "solute_idx.npy")},
            "outputs": {"records": {"path": str(OUT / f"{name}.csv")}},
            "module": {"config": config()}}
    if admission:
        inst["admission"] = {"registry": str(REG), "declaration": str(DECL),
                             "system_xml": str(S4 / "S4_system.xml"), "structure": str(S4 / "S4_complex.cif")}
    p = OUT / f"{name}.instance.json"
    p.write_text(json.dumps(inst, indent=1))
    return p


def run(name, admission):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(HERE)] + (
        [os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    cmd = [PY, "-m", "molink.cli", "run", "--manifest", str(MANIFEST), "--instance", str(instance(name, admission)),
           "--total-steps", "1000", "--driver", "s4_driver:build_simulation"]
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    (OUT / f"{name}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    print(f"run {name}: exit {p.returncode} in {time.monotonic() - t0:.1f} s", flush=True)
    return p


def rows(name):
    with open(OUT / f"{name}.csv") as fh:
        return list(csv.DictReader(fh))


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree(REG, ignore_errors=True)
    OUT.mkdir(parents=True)
    summary = {}
    # 1. admit + register (config identical to the run's module.config)
    d = json.loads(DECL.read_text())
    d["config"] = config()
    decl = parse_declaration(d)
    doc, _, _ = import_openmm_system(S4 / "S4_system.xml", S4 / "S4_complex.cif")
    system = PhysicalSystemDoc.model_validate(doc)
    fields = yaml.safe_load(MANIFEST.read_text())["outputs"]["records"]["fields"]
    t0 = time.monotonic()
    rep = admit_plugin(decl, system, a2_s4.frames()[0] / 10.0, {}, molink_fields=fields, runtime_columns=("flag",))
    summary["admission"] = {"verdict": rep.verdict, "seconds": round(time.monotonic() - t0, 1),
                            "translation_relative_shift": rep.measured.get("translation_relative_shift")}
    print("admission:", summary["admission"], flush=True)
    if rep.verdict != "admitted":
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        sys.exit(1)
    register(REG, decl, system, rep)
    # 2. / 3. runs A (admission) and B (no admission block)
    pa, pb = run("A_admitted", True), run("B_plain", False)
    summary["run_A_exit"], summary["run_B_exit"] = pa.returncode, pb.returncode
    if pa.returncode == 0 and pb.returncode == 0:
        ra, rb = rows("A_admitted"), rows("B_plain")
        cols = [c for c in ra[0] if c not in TIMING_COLS]
        diff = [(i, c, ra[i][c], rb[i][c]) for i in range(min(len(ra), len(rb))) for c in cols if ra[i][c] != rb[i][c]]
        summary["frames"] = [len(ra), len(rb)]
        summary["compared_columns"] = cols
        summary["A_vs_B_differences"] = diff
        meta_a = json.load(open(OUT / "A_admitted.csv.meta.json"))["admission"]
        meta_b = json.load(open(OUT / "B_plain.csv.meta.json"))["admission"]
        summary["meta_admission"] = {"A": meta_a, "B": meta_b}
    # 4. retire, run C must be refused
    retire(REG, decl.name, "H1-6 end-to-end: not needed any more")
    pc = run("C_after_retire", True)
    summary["run_C_exit"] = pc.returncode
    summary["run_C_refusal"] = [l for l in pc.stderr.splitlines() if "HI-PLG" in l]
    summary["run_C_wrote_csv"] = (OUT / "C_after_retire.csv").exists()
    summary["history"] = [json.loads(l)["action"] for l in (REG / decl.name / "history.jsonl").read_text().splitlines()]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "compared_columns"}, indent=1, default=str))


if __name__ == "__main__":
    main()
