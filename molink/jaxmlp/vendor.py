"""厂商算子清单(2026-12-22;docs/DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md §3.4):含厂商 custom-call 的
模型目录里放一份 vendor_ops.json,写明运行时要装哪些库、要设哪些环境变量。运行入口(JaxForce、module_graph)据此检查,缺了就打印
提示;不替用户设环境变量(用户 2026-12-04:"写脚本但是务必文档提示之后所有人"),也不拦运行。

  {"format": "molink.vendor_ops/1",
   "vendors": [{"vendor": "cuequivariance", "versions": {...}, "preload_libs": [...], "ops_library": "...",
                "plans": "cueq_plans.txt", "required_env": {"CUEQUIVARIANCE_OPS_U1D_ALGOS": {"value": "4", "why": "..."}}}]}

库的实际装载路径以 cueq_plans.txt 的 PRELOAD / OPS_JAX 行为准(sdk/examples/jax_probe/cueq_loader.h 只读它);本文件同一份信息
给检查和人看。12-22 之前导出的模型没有这个文件:从 meta.json 推出同样的要求。

  python -m molink.jaxmlp.vendor check MODEL_DIR                          打印缺什么(有缺返回 1)
  python -m molink.jaxmlp.vendor localize SRC DST --map FROM=TO [...]     复制模型目录,把库路径前缀 FROM 换成 TO(例如换到本地盘)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

FILE = "vendor_ops.json"
FORMAT = "molink.vendor_ops/1"
CUEQ_ENV = {"CUEQUIVARIANCE_OPS_U1D_ALGOS": {
    "value": "4", "why": "without it the first Context takes 4-7 times as long (experiments/2026-12-04_cueq_cache/RESULTS.md); "
                         "speed and results afterwards are the same. Re-check after a cuEquivariance, model or GPU change"}}
_warned: set = set()


def cueq_entry(preload, ops_library, versions, plans="cueq_plans.txt") -> dict:
    return {"vendor": "cuequivariance", "versions": dict(versions or {}), "preload_libs": list(preload), "ops_library": ops_library,
            "plans": plans, "required_env": CUEQ_ENV}


def write(model_dir: str, vendors: list) -> None:
    with open(os.path.join(model_dir, FILE), "w") as fh:
        json.dump({"format": FORMAT, "vendors": vendors}, fh, indent=1)


def _plan_libs(path: str) -> list:
    """cueq_plans.txt 的 PRELOAD / OPS_JAX 路径(文件开头几行)。"""
    libs = []
    with open(path) as fh:
        for line in fh:
            key, _, rest = line.rstrip("\n").partition(" ")
            if key == "PLAN":
                break
            if key in ("PRELOAD", "OPS_JAX"):
                libs.append((key, rest))
    return libs


def read(model_dir: str) -> list:
    """模型目录的厂商清单;没有厂商算子时为空表。"""
    p = os.path.join(model_dir, FILE)
    if os.path.isfile(p):
        d = json.load(open(p))
        if d.get("format") != FORMAT:
            raise ValueError(f"{p}: format {d.get('format')!r}, expected {FORMAT!r}")
        return d["vendors"]
    meta = os.path.join(model_dir, "meta.json")
    m = json.load(open(meta)) if os.path.isfile(meta) else {}
    if not m.get("cueq_plans"):
        return []
    ops = [c.get("library") for c in m.get("custom_calls") or []]
    return [cueq_entry(m.get("preload") or [], ops[0] if ops else None, m.get("versions"), m["cueq_plans"])]


def problems(model_dir: str, env=None) -> list:
    """缺的环境变量与库文件,每条一句话。"""
    env = os.environ if env is None else env
    out = []
    for v in read(model_dir):
        for name, r in (v.get("required_env") or {}).items():
            if env.get(name) != r["value"]:
                out.append(f"{v['vendor']}: set {name}={r['value']} in the run script (now {env.get(name)!r}): {r['why']}")
        plans = os.path.join(model_dir, v.get("plans") or "")
        libs = [p for _k, p in _plan_libs(plans)] if os.path.isfile(plans) else [*v["preload_libs"], v["ops_library"]]
        out += [f"{v['vendor']}: library not found: {p}" for p in libs if p and not os.path.isfile(p)]
    return out


def warn(model_dir: str) -> None:
    """打印 problems();同一条在一个进程里只打印一次。"""
    for p in problems(model_dir):
        if p not in _warned:
            _warned.add(p)
            print(f"WARNING {model_dir}: {p}", file=sys.stderr, flush=True)


def localize(src: str, dst: str, mapping: dict) -> int:
    """复制模型目录并换库路径前缀;返回换掉的路径数。"""
    def sub(p):
        for a, b in mapping.items():
            if p == a or p.startswith(a.rstrip("/") + "/"):
                return b.rstrip("/") + p[len(a.rstrip("/")):]
        return p
    vendors = read(src)
    if not vendors:
        raise ValueError(f"{src} has no vendor libraries")
    shutil.copytree(src, dst)  # dst 已存在时报错,不覆盖
    n = 0
    for v in vendors:
        plans = os.path.join(dst, v["plans"])
        head = dict.fromkeys(f"{k} {p}" for k, p in _plan_libs(plans))
        text = open(plans).read()
        for line in head:
            k, _, p = line.partition(" ")
            if sub(p) != p:
                text = text.replace(line + "\n", f"{k} {sub(p)}\n", 1)
                n += 1
        with open(plans, "w") as fh:
            fh.write(text)
        v["preload_libs"], v["ops_library"] = [sub(p) for p in v["preload_libs"]], sub(v["ops_library"] or "")
    write(dst, vendors)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="vendor libraries of an exported model")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check").add_argument("model_dir")
    lo = sp.add_parser("localize")
    lo.add_argument("src")
    lo.add_argument("dst")
    lo.add_argument("--map", action="append", required=True, metavar="FROM=TO")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        ps = problems(a.model_dir)
        print("\n".join(ps) if ps else "ok")
        return 1 if ps else 0
    n = localize(a.src, a.dst, dict(m.split("=", 1) for m in a.map))
    print(f"{n} library path(s) changed in {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
