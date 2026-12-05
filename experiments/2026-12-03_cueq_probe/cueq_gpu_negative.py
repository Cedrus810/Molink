"""B2-5 负对照(openmm_dev 进程,不 import jax):把导出目录复制一份、改坏 cueq_plans.txt,建 Context 应报错且写明原因。
  bad_ops_jax   OPS_JAX 指向不存在的文件          -> dlopen ... failed
  bad_handle    第 0 个 plan 的 handle_at_export 改成 7 -> cueq handle mismatch
  bad_format    meta.handle_mode 改成 "rewrite"     -> handle_mode 'rewrite' not supported
用法:cueq_gpu_negative.py <model_dir> <libmolink_jax_mlp.so> <work_dir> <out.json>
"""
import json
import os
import shutil
import sys

import numpy as np
import openmm as mm

from molink.jaxmlp.force import JaxForce, ensure_neighbor_source

MDIR, LIB, WORK, OUT = sys.argv[1:5]
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
cuda = mm.Platform.getPlatformByName("CUDA")


def variant(name, edit_plans=None, edit_meta=None):
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in ("model.pjrt", "meta.json", "cueq_plans.txt"):
        shutil.copy(os.path.join(MDIR, f), d)
    if edit_plans:
        p = os.path.join(d, "cueq_plans.txt")
        lines = open(p).read().splitlines()
        open(p, "w").write("\n".join(edit_plans(lines)) + "\n")
    if edit_meta:
        p = os.path.join(d, "meta.json")
        m = json.load(open(p))
        edit_meta(m)
        json.dump(m, open(p, "w"), indent=1)
    return d


def bad_ops(lines):
    return ["OPS_JAX /nonexistent/libcue_ops_jax.so" if x.startswith("OPS_JAX ") else x for x in lines]


def bad_handle(lines):
    out, first = [], True
    for x in lines:
        if x.startswith("PLAN ") and first:
            f = x.split()
            f[-2] = "7"
            x, first = " ".join(f), False
        out.append(x)
    return out


cases = {"bad_ops_jax": (variant("bad_ops_jax", edit_plans=bad_ops), "dlopen /nonexistent/libcue_ops_jax.so failed"),
         "bad_handle": (variant("bad_handle", edit_plans=bad_handle), "cueq handle mismatch for plan 0"),
         "bad_format": (variant("bad_format", edit_meta=lambda m: m.update(handle_mode="rewrite")),
                        "handle_mode 'rewrite' not supported")}
result = {}
for name, (d, expect) in cases.items():
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ensure_neighbor_source(s, 0.5, periodic=True)
    s.addForce(JaxForce(d, module=LIB, force_group=1))
    try:
        ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
        ctx.setPositions(c["cubic/pos"])
        ctx.getState(getEnergy=True)
        msg, raised = "", False
    except Exception as e:  # OpenMMException 带模块 create 的报错
        msg, raised = str(e), True
    ok = raised and expect in msg
    result[name] = {"raised": raised, "expected_substring": expect, "message": msg, "pass": ok}
    print(f"{name}: {'ok' if ok else 'FAIL'}: {msg}", flush=True)
result["pass"] = all(v["pass"] for v in result.values())
json.dump(result, open(OUT, "w"), indent=1)
print("pass", result["pass"], flush=True)
