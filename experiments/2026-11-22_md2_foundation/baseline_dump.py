"""D1 "不改行为"的基线(docs/PLAN_2026-11-22_MD2_FOUNDATION.md §2 D1)。

改注册表之前和之后各跑一次,输出目录逐文件 diff 必须为空:
  fusion.propose、cost.select(固定常数表,tests/fusion/test_cost.py 的 CONSTS)、cost.predict_plan、
  force_region.export(fuse 关 / 开 × 有无常数表 × 有无全局参数绑定)、
  派生出的类型集合(FUSIBLE_BATCH_TYPES、GLOBAL_BOUNDARY_TYPES、FORCE_BLOCK_TYPES 等)。
纯 Python,不需要 GPU。用法:python baseline_dump.py <outdir>
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/ruigengji/molink"
sys.path.insert(0, os.path.join(ROOT, "compiler"))
sys.path.insert(0, os.path.join(ROOT, "compiler", "kernelcraft", "tests"))

from kernelcraft.analysis import cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.runtime import executor, force_region  # noqa: E402
from kernelcraft.verification import systems  # noqa: E402
from fusion.test_cost import CONSTS, _spec  # noqa: E402


def dump(out, name, obj):
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, sort_keys=True, ensure_ascii=False, indent=1, default=sorted)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    model = cost.Model(CONSTS)
    cases = {
        "cv_md_8_8": systems.cv_md_system(8, 8),
        "cv_md_2_0": systems.cv_md_system(2, 0),
        "cv_md_0_3": systems.cv_md_system(0, 3),
        "cost_k2": (_spec(2),),
        "cost_k8_d4": (_spec(8, n_dist=4),),
        "cost_big": (_spec(15, big=256),),
        "cost_single_big": (_spec(0, big=256),),
    }
    for name, tup in cases.items():
        spec, refs = tup[0], (tup[4] if len(tup) > 4 else None)
        ir = build_step_ir(copy.deepcopy(spec))
        fp = fusion.propose(ir)
        sel = cost.select(ir, fp, model)
        dump(out, f"{name}.propose", fp)
        dump(out, f"{name}.select", sel)
        dump(out, f"{name}.predict", {"b1": cost.predict_plan(model, ir, None),
                                      "propose": cost.predict_plan(model, ir, fp),
                                      "select": cost.predict_plan(model, ir, sel)})
        gm = {}
        for o in spec["operators"]:
            if o["type"] == "cv_distance_bias":
                gm[f"{o['name']}.k"] = f"k_{o['name']}"
                gm[f"{o['name']}.d0"] = f"d0_{o['name']}"
            elif o["type"] == "cv_contact_bias":
                gm[f"{o['name']}.k"] = f"k_{o['name']}"
                gm[f"{o['name']}.c0"] = "c0_shared"
        for fuse in (False, True):
            for cc in (None, CONSTS):
                for g in (None, gm):
                    tag = f"fuse{int(fuse)}_cost{int(cc is not None)}_glob{int(g is not None)}"
                    try:
                        r = force_region.export(copy.deepcopy(spec), refs=refs, fuse=fuse, cost_consts=cc, globals_map=g)
                    except Exception as e:  # 记下报错本身,改动前后也要一致
                        r = {"error": f"{type(e).__name__}: {e}"}
                    dump(out, f"{name}.export_{tag}", r)
    dump(out, "derived_sets", {
        "FUSIBLE_BATCH_TYPES": sorted(fusion.FUSIBLE_BATCH_TYPES),
        "ELEMENTWISE_TYPES": sorted(fusion.ELEMENTWISE_TYPES),
        "GLOBAL_BOUNDARY_TYPES": sorted(fusion.GLOBAL_BOUNDARY_TYPES),
        "FORCE_BLOCK_TYPES": sorted(executor.FORCE_BLOCK_TYPES),
    })
    print("dumped", len(os.listdir(out)), "files to", out)


if __name__ == "__main__":
    main()
