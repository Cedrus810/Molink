"""按 spec 驱动的一次运行(V1-0 处理 V0 验收遗留 U2;05 §1 execution / validation)。

读取 spec 的:
- execution.trace 五个开关:json_ir、dot → 计划层工件(字节级复现,I5/I8);
  timeline、buffer_lifetimes、write_counts → trace 报告对应段(timeline 含时间,执行层)。
  开关为 false 的段不产出。
- validation:nve_steps 作缺省步数;tolerance_policy、oracle 原样记入结果
  (本函数不做数值对照,对照在 verification/oracle_harness.py)。

out_dir 为 None 时不写文件,工件以字符串/字典返回(测试用,不落盘)。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..analysis import fusion
from ..analysis.build import build_step_ir
from ..tools.dump import dot as dot_dump
from ..tools.dump import json_ir
from . import executor, trace

TRACE_SWITCHES = ("dot", "json_ir", "timeline", "buffer_lifetimes", "write_counts")


def run_spec(lib, spec, masses, positions, velocities, nsteps=None, record_every=1,
             refs=None, base_dir=None, out_dir=None, fuse=False, fusion_constraints=None,
             graph=None, memory_plan=False, cost_consts=None):
    """fuse=True:按 analysis.fusion.propose(ir, fusion_constraints) 的 accepted 组发射
    V1-1 模板(V1-3);融合计划随结果返回并落盘 fusion_plan.json。
    graph(V1-4):None / "instantiate" / "update",见 executor.run;graph 模式下 trace 报告的
    timeline 段为空(无逐 kernel 事件),另记 graph 段(相位数、节点数、捕获/实例化/更新耗时)。
    memory_plan(V1-5):True = arena 内存计划(见 executor.run);trace 报告加 memory 段。
    cost_consts(V1-6):给出标定常数表时(fuse=True),融合计划经 analysis.cost.select 按预测成本改写
    (子组划分 + lowering 选择),决定与各选项预测时间随 fusion_plan.json 落盘。"""
    sw = spec["execution"]["trace"]
    val = spec["validation"]
    nsteps = int(val["nve_steps"]) if nsteps is None else int(nsteps)
    ir = build_step_ir(spec)
    artifacts = {}
    if sw["json_ir"]:
        artifacts["plan.ir.json"] = json_ir.dump_json(ir)
    if sw["dot"]:
        artifacts["plan.ir.dot"] = dot_dump.dump_dot(ir)

    fplan = fusion.propose(ir, fusion_constraints) if fuse else None
    if fplan is not None and cost_consts is not None:
        from ..analysis import cost
        fplan = cost.select(ir, fplan, cost.Model(cost_consts), base_dir=base_dir,
                            constraints=fusion_constraints)
    if fplan is not None:
        artifacts["fusion_plan.json"] = json.dumps(fplan, sort_keys=True, indent=2,
                                                   ensure_ascii=False) + "\n"
    plan = executor.lower(ir, spec, masses, positions, velocities, refs=refs,
                          base_dir=base_dir, fusion_plan=fplan)
    res = executor.run(lib, plan, nsteps, record_every=record_every,
                       trace_steps=1 if sw["timeline"] else 0, graph=graph,
                       memory_plan=memory_plan)
    rep = trace.report(ir, res, nsteps)
    tr = {k: rep[k] for k in ("timeline", "buffer_lifetimes", "write_counts") if sw[k]}
    tr.update({"launch_counts": rep["launch_counts"], "sync_count": rep["sync_count"]})
    if memory_plan:
        mem = res["trace"]["memory"]
        tr["memory"] = {k: mem[k] for k in ("allocated_bytes", "allocations", "merged")}
    if graph is not None:
        g = res["trace"]["graph"]  # 只放计数类字段;耗时属执行层,留在 result 里
        tr["graph"] = {"mode": g["mode"], "phases": g["phases"],
                       "nodes_per_graph": g["nodes_per_graph"],
                       "kernels_per_step": res["trace"]["kernels_per_step"],
                       "updates": g["updates"]}
    artifacts["trace_report.json"] = json.dumps(tr, sort_keys=True, indent=2,
                                                ensure_ascii=False) + "\n"
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, text in artifacts.items():
            (out / name).write_text(text, encoding="utf-8")
    return {
        "ir": ir, "plan": plan, "result": res, "artifacts": artifacts, "nsteps": nsteps,
        "fusion_plan": fplan,
        "validation": {"tolerance_policy": val["tolerance_policy"], "oracle": val["oracle"]},
    }
