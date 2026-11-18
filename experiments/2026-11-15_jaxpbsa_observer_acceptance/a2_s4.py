"""JAXPBSA observer PoC 验收:真实体系 A2 + S1(设计稿 docs/JAXPBSA_OBSERVER_DESIGN.md §4)。

体系:JAXPBSA 在线功能自己的开发体系 S4(scripts/online_overhead.py 同一构建:S4_solvated.pdb + ff14SB/tip3p,
溶质 = 前 n_atoms=1835 个原子,配体 180;参考坐标 = S4_prod_final.xml)。已存帧 = data/md/S4_dry.dcd 的 6 帧。
analyzer 参数:fluctuation_allowance=3.79 Å(见 KW;不传 pilot_coords_A:PoC 的 config 只能传 JSON,1000 帧数组传不过去,见验收文档)。

子命令(各自一个新进程,JAX 各自编译):
  sync  <out.csv>   同步 PBSAReporter(JAXPBSA 原版,on_violation=flag)逐帧 report
  molink <out.csv>  PoC ObserverReporter + PoC build(实例文件由本脚本写:PoC write_instance_files
                    在溶剂化体系上抛 ValueError,见验收文档),逐帧 report
  s1                ONLINE_PLAN S1 第 2 条:PDB 回读后 assign_radii 与原 Topology 逐位比较(溶质原子)
  compare <sync1> <sync2> <molink>  逐列比较;sync1 vs sync2 = 同一通路重复运行的差(噪声参照)
仓库都只读;产物写到本目录 out/。
"""
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
POC = HERE.parent / "2026-11-15_jaxpbsa_observer_poc"
R = Path("/home/ruigengji/JAXPBSA")
sys.path.insert(0, str(POC))
sys.path.insert(0, str(R))

import numpy as np  # noqa: E402

FRAMES = [0, 2000, 4000, 6000, 8000, 9999]
# 网格定尺的涨落量:OnlineMMPBSA 要求 pilot_coords_A / fluctuation_allowance / padding 三选一。推荐的 pilot([1000,N,3] 数组)
# 经 PoC 的纯 JSON config 传不过去,两条通路统一用标量 fluctuation_allowance;3.79 Å 取自 OnlineMMPBSA 报错里引用的
# RESULTS §16.9("S4 上单帧比 10 ns 轨迹欠 3.79 Å")。
KW = {"fluctuation_allowance": 3.79}
# 复验(修复后):CFG 由环境变量 A2_CFG 选。
#   fa   = 第一轮(上面的 KW;实例文件由本脚本写,绕开修复前的 B1)
#   prod = JAXPBSA 推荐配置:pilot_coords_A = S4_dry.dcd 前 1000 帧(同 online_overhead._pilot),经 PoC 修复后的
#          write_instance_files 写 .npy(B2),PDB 由它自己写(不给 full_positions_A,溶剂行填 0;B1)
#   flag = 网格同 fa,flag 阈值 margin_min = 1000 Å(同步:PBSAReporter(margin_min=…);MOLINK:B6 的 module config),
#          每帧都因 margin_A < margin_min 被 flag,验 flag 分支;只用前 2 帧。
#          (初试 padding=2 Å 不可行:OnlineMMPBSA 预热自检在参考帧 margin_A=-1.29 Å 时拒绝构建,online.py:304)
CFG = os.environ.get("A2_CFG", "fa")
FIELDS = ["e_coul_rl", "e_lj_rl", "g_pb_complex", "g_pb_receptor", "g_pb_ligand", "delta_g_pb",
          "sasa_complex", "sasa_receptor", "sasa_ligand", "delta_g_sa", "delta_g_mmpbsa",
          "iter_c", "iter_r", "iter_l", "converged", "sa_ok", "margin_A", "margin_lig_A"]


def system():
    import openmm as mm
    import openmm.app as app
    from openmm import unit
    pdb = app.PDBFile(str(R / "data/md/S4_solvated.pdb"))
    st = mm.XmlSerializer.deserialize((R / "data/md/S4_prod_final.xml").read_text())
    ff = app.ForceField("amber/ff14SB.xml", "amber/phosaa14SB.xml", "amber/tip3p_standard.xml")
    sysm = ff.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,
                           constraints=app.HBonds)
    pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
    meta = json.loads((R / "data/prepared/S4_meta.json").read_text())
    n = int(meta["n_atoms"])
    return sysm, pdb.topology, pos, np.arange(n), np.asarray(meta["ligand_idx"]), pos[:n]


_TRAJ = None


def _traj():
    global _TRAJ
    if _TRAJ is None:
        import mdtraj as md
        _TRAJ = md.load(str(R / "data/md/S4_dry.dcd"), top=str(R / "data/prepared/S4_complex.pdb"))
    return _TRAJ


def frames():
    sel = FRAMES[:2] if CFG == "flag" else FRAMES
    return [(_traj().xyz[i] * 10.0).astype(np.float64) for i in sel]


def kwargs():
    if CFG == "prod":
        return {"pilot_coords_A": (_traj().xyz[:1000] * 10.0).astype(np.float64)}
    return dict(KW)


MARGIN_MIN = 1000.0 if CFG == "flag" else None


class State:
    def __init__(self, coords, t):
        self.coords, self.t = coords, t

    def getPositions(self, asNumpy=False):
        from openmm import unit
        return unit.Quantity(self.coords, unit.angstrom)

    def getTime(self):
        from openmm import unit
        return unit.Quantity(self.t, unit.picosecond)


def write_files(sysm, topology, full_pos, solute_idx, lig, ref, out_dir):
    """与 PoC write_instance_files 相同的文件集,但 PDB 用全体系坐标(溶剂化拓扑)。"""
    import openmm as mm
    from openmm import unit
    from openmm.app import PDBFile
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "system.xml").write_text(mm.XmlSerializer.serialize(sysm))
    with (out_dir / "topology.pdb").open("w") as h:
        PDBFile.writeFile(topology, unit.Quantity(full_pos, unit.angstrom), h)
    np.save(out_dir / "solute_idx.npy", solute_idx)
    np.save(out_dir / "ligand_local_idx.npy", lig)
    np.save(out_dir / "ref_coords.npy", ref)
    return {"system_xml": str(out_dir / "system.xml"), "topology_pdb": str(out_dir / "topology.pdb"),
            "solute_idx": str(out_dir / "solute_idx.npy"),
            "ligand_local_idx": str(out_dir / "ligand_local_idx.npy"),
            "ref_coords": str(out_dir / "ref_coords.npy"), "analyzer_kwargs": dict(KW)}


def run_sync(out):
    from jaxpbsa.online import OnlineMMPBSA, PBSAReporter
    sysm, top, _pos, idx, lig, ref = system()
    an = OnlineMMPBSA(sysm, top, idx, lig, ref, **kwargs())
    rep = PBSAReporter(an, 25000, idx, out_csv=out, on_violation="flag", margin_min=MARGIN_MIN)
    flagged = []  # 每帧是否被 flag(n_flagged 增量)——同步通路的 flag 不进 CSV,只体现在计数
    for k, c in enumerate(frames()):
        before = rep.n_flagged
        rep.report(SimpleNamespace(currentStep=25000 * (k + 1)), State(c, float(FRAMES[k])))
        flagged.append([25000 * (k + 1), rep.n_flagged > before])
    rep.close()
    Path(out + ".flags.json").write_text(json.dumps(flagged) + "\n")
    print(f"sync done n_flagged={rep.n_flagged} sizing={an.sizing}", flush=True)


def run_molink(out):
    from molink_poc.manifest_check import load_manifest
    from molink_poc.runtime import ObserverReporter
    sysm, top, pos, idx, lig, ref = system()
    if CFG == "fa":
        cfg = write_files(sysm, top, pos, idx, lig, ref, Path(out).parent / "instance_files")
    else:  # 修复后:直接用 PoC 自带的 write_instance_files(B1/B2 的复验对象)
        from molink_poc.jaxpbsa_entry import write_instance_files
        cfg = write_instance_files(sysm, top, idx, lig, ref, Path(out).parent / f"instance_files_{CFG}",
                                   analyzer_kwargs=kwargs(), margin_min=MARGIN_MIN)
    inst = {"interval_steps": 25000, "max_pending": len(FRAMES), "on_backlog": "error",
            "on_violation": "flag", "atoms": {"indices": [int(i) for i in idx]},
            "outputs": {"records": {"path": out}}, "module": {"config": cfg}}
    man = load_manifest(POC / "manifests/jaxpbsa_observer.yaml")
    with ObserverReporter(man, instance=inst, close_timeout=3600) as rep:
        for k, c in enumerate(frames()):
            rep.report(SimpleNamespace(currentStep=25000 * (k + 1)), State(c, float(FRAMES[k])))
    print(f"molink done n_flagged={rep.n_flagged} reports={rep.n_reports}", flush=True)


def run_s1():
    from openmm.app import PDBFile
    from jaxpbsa.openmm_io import assign_radii
    sysm, top, pos, idx, lig, ref = system()
    if CFG == "fa":
        cfg = write_files(sysm, top, pos, idx, lig, ref, HERE / "out" / "s1_files")
    else:  # 修复后:PoC 自带 write_instance_files 写的 PDB(溶剂行填 0)
        from molink_poc.jaxpbsa_entry import write_instance_files
        cfg = write_instance_files(sysm, top, idx, lig, ref, HERE / "out" / f"s1_files_{CFG}")
    re_top = PDBFile(cfg["topology_pdb"]).topology
    # assign_radii 返回全体系长度、非溶质为 NaN(radii.py 文档),只比溶质部分
    a = np.asarray(assign_radii(top, "mbondi2", atom_indices=list(map(int, idx))))[idx]
    b = np.asarray(assign_radii(re_top, "mbondi2", atom_indices=list(map(int, idx))))[idx]
    res = {"n_solute": int(idx.size), "atoms_original": top.getNumAtoms(), "atoms_reloaded": re_top.getNumAtoms(),
           "bitwise_equal": bool(np.array_equal(a, b)), "max_abs_diff": float(np.max(np.abs(a - b))),
           "n_differ": int(np.sum(a != b))}
    name = "s1.json" if CFG == "fa" else f"s1_{CFG}.json"
    (HERE / "out" / name).write_text(json.dumps(res, indent=1) + "\n")
    print("s1", res, flush=True)


def _rows(p):
    with open(p) as h:
        return list(csv.DictReader(h))


def run_compare(s1, s2, m):
    A, M = _rows(s1), _rows(m)
    B = _rows(s2) if s2 != "-" else A
    out = {"n_rows": [len(A), len(B), len(M)], "columns": {}}
    for col in ["step", "time_ps"] + FIELDS:
        def num(rows):
            v = [r[col] for r in rows]
            if v and v[0] in ("True", "False"):
                return np.array([x == "True" for x in v], dtype=float)
            return np.array(v, dtype=float)
        a, b, mm_ = num(A), num(B), num(M)
        scale = max(np.max(np.abs(a)), 1e-300)
        out["columns"][col] = {"max_abs_sync_repeat": float(np.max(np.abs(a - b))),
                               "max_abs_molink_vs_sync": float(np.max(np.abs(mm_ - a))),
                               "rel_molink_vs_sync": float(np.max(np.abs(mm_ - a)) / scale)}
    # flag:同步通路的 flag 体现在 PBSAReporter.n_flagged 与首帧打印(见 sync 的 stdout);这里只列 MOLINK 的 flag 列
    flags = [[rm["step"], bool(rm["flag"]), rm["flag"][:60]] for rm in M]
    sf = Path(s1 + ".flags.json")
    if sf.exists():
        sync_flags = json.loads(sf.read_text())
        out["flag_rows_agree"] = [bool(a[1]) == f[1] for a, f in zip(sync_flags, flags)]
        out["sync_flags"] = sync_flags
    out["molink_flags"] = flags
    (Path(m).parent / ("compare.json" if CFG == "fa" else f"compare_{CFG}.json")).write_text(
        json.dumps(out, indent=1) + "\n")
    worst = max(v["max_abs_molink_vs_sync"] for v in out["columns"].values())
    noise = max(v["max_abs_sync_repeat"] for v in out["columns"].values())
    print(f"rows {out['n_rows']}  max|molink-sync|={worst:.3e}  max|sync-sync|={noise:.3e}", flush=True)
    for col, v in out["columns"].items():
        print(f"  {col:15s} repeat {v['max_abs_sync_repeat']:.2e}  molink {v['max_abs_molink_vs_sync']:.2e}"
              f"  rel {v['rel_molink_vs_sync']:.1e}")
    print("molink flags:", flags, flush=True)
    if "flag_rows_agree" in out:
        print("sync flags:", out["sync_flags"], " 逐行一致:", out["flag_rows_agree"], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"sync": lambda: run_sync(sys.argv[2]), "molink": lambda: run_molink(sys.argv[2]),
     "s1": run_s1, "compare": lambda: run_compare(*sys.argv[2:5])}[cmd]()
