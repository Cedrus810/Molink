"""OpenMM XML 往返的稳定性（2026-12-16）：同一份 XML 在一个进程里反复 deserialize → serialize，数和原文不同的次数。
用法：xml_roundtrip.py <system.xml> <rounds>；PYTHONPATH / OPENMM_KOKKOS_PLUGIN_DIR 指向要测的构建。"""
import os
import sys

import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402,F401

x1 = open(sys.argv[1]).read()
bad = []
for k in range(int(sys.argv[2])):
    x2 = mm.XmlSerializer.serialize(mm.XmlSerializer.deserialize(x1))
    if x2 != x1:
        a, b = x1.splitlines(), x2.splitlines()
        i = next(j for j in range(min(len(a), len(b))) if a[j] != b[j])
        bad.append((k, a[i].strip()[:90], b[i].strip()[:90]))
print(f"{len(bad)} of {sys.argv[2]} round trips differ")
for k, a, b in bad[:5]:
    print(f"  round {k}:\n    in : {a}\n    out: {b}")
