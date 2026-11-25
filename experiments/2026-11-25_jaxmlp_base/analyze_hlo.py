"""任务 4:数优化后 HLO 的融合个数(回答用户 11-19"我们编译 jax 的时候 难道就没有核融合吗")。
读 hlo_dump_<tag>/ 里最大的 *after_optimizations.txt(主模块),统计:
  - 各 computation 里的 fusion 指令(按 kind:kLoop / kInput / kOutput / kCustom),custom-call(按 target,如 cuBLAS gemm);
  - ENTRY 与 while 循环体里会发射 kernel 的指令数(fusion、custom-call、以及未融合的计算指令;不计 parameter / constant /
    bitcast / tuple / get-tuple-element 这类不发射的),作为"每步大约多少次 kernel 发射"的下界读数(while 循环体按每次迭代算一次)。
用法:analyze_hlo.py <dump_dir> [...]
"""
import collections
import glob
import os
import re
import sys

NOLAUNCH = {"parameter", "constant", "bitcast", "tuple", "get-tuple-element", "copy-start", "copy-done",
            "after-all", "partition-id", "replica-id", "opt-barrier"}
INSTR = re.compile(r"^\s*(?:ROOT\s+)?%?[\w.\-]+\s*=\s*[^=]*?\s([a-z][a-z0-9\-]*)\(")


def computations(text):
    """{name: (is_entry, [lines])}"""
    out, cur, name, entry = {}, None, None, False
    for ln in text.splitlines():
        m = re.match(r"^(ENTRY\s+)?%?([\w.\-]+)\s.*\{\s*$", ln)
        if m and not ln.startswith(" "):
            name, entry, cur = m.group(2), bool(m.group(1)), []
            continue
        if ln.startswith("}") and cur is not None:
            out[name] = (entry, cur)
            cur = None
            continue
        if cur is not None:
            cur.append(ln)
    return out


def analyze(d):
    files = glob.glob(os.path.join(d, "*after_optimizations.txt"))
    if not files:
        print(f"{d}: no *after_optimizations.txt")
        return
    f = max(files, key=os.path.getsize)
    text = open(f).read()
    comps = computations(text)
    fusion_kind = collections.Counter(re.findall(r"\bfusion\(.*?kind=(k\w+)", text))
    targets = collections.Counter(re.findall(r'custom_call_target="([^"]+)"', text))
    bodies = set(re.findall(r"\bbody=%?([\w.\-]+)", text)) | set(re.findall(r"\bcondition=%?([\w.\-]+)", text))
    launch = collections.Counter()
    whiles = 0
    for name, (entry, lines) in comps.items():
        if not (entry or name in bodies):
            continue
        for ln in lines:
            m = INSTR.match(ln)
            if not m:
                continue
            op = m.group(1)
            if op == "while":
                whiles += 1
            if op not in NOLAUNCH and op != "while":
                launch[op] += 1
    print(f"== {os.path.basename(d)}: {os.path.basename(f)} ({len(text) // 1024} KiB, {len(comps)} computations)")
    print(f"  fusion instructions by kind: {dict(fusion_kind)} (total {sum(fusion_kind.values())})")
    print(f"  custom-call targets: {dict(targets)}")
    print(f"  while loops in ENTRY / loop bodies: {whiles}")
    print(f"  kernel-launching instructions in ENTRY + loop bodies: {sum(launch.values())} -> {dict(launch.most_common(12))}")


for d in sys.argv[1:]:
    analyze(d)
