"""force_provider_gpu_v1 的校准测量（ADR-008 §4）：pair_mlp（jax_mlp，CUDA mixed）在 cubic、md 两个构型上，
用与 oracle 相同的函数量：20 次重复求值的抖动、16 个原子在步长 1e-4…3e-3 nm 下力对五点差分的 scaled residual、
平移与最小镜像下的相对能量变化；再量两个缺陷对照（力取反、力 ×1.01）的 residual，确认阈值能把它们分开。
用法：calibrate.py <instance.json> <manifest.yaml> <out.json>"""
import json
import sys

import numpy as np

from molink.forces.admission import _hir, admission_config, evaluator

inst = json.load(open(sys.argv[1]))
_hir()
from hamiltonianir.plugins.oracle import _TRANSLATION_DELTA, _fd_subset, fd_atoms  # noqa: E402
from hamiltonianir.derivatives import scaled_residual  # noqa: E402

cfg = admission_config(sys.argv[2], inst)
fn = evaluator(cfg)
import openmm as mm  # noqa: E402
src = mm.XmlSerializer.deserialize(open(cfg["system_xml"]).read())
box = np.array([v.value_in_unit(mm.unit.nanometer) for v in src.getDefaultPeriodicBoxVectors()], float)
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
out = {"config": cfg, "box_nm": box.tolist(), "conformations": {}}
for tag in ("cubic", "md"):
    q = np.load(f"/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/{tag}_pos.npy").astype(float)
    e, f = fn(q, box)
    fmax = float(np.max(np.abs(f)))
    reps = [fn(q, box) for _ in range(20)]
    det_e = max(abs(x - e) for x, _ in reps) / max(abs(e), 1.0)
    det_f = max(float(np.max(np.abs(y - f))) for _, y in reps) / max(fmax, 1.0)
    atoms = fd_atoms(len(q), 16)
    fd = {}
    for h in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        g = _fd_subset(q, lambda p: fn(p, box)[0], atoms, h)
        fd[str(h)] = {"residual": scaled_residual(f[atoms], -g),
                      "flip_forces": scaled_residual(-f[atoms], -g),
                      "scale_1.01": scaled_residual(1.01 * f[atoms], -g)}
    e_t = fn(q + _TRANSLATION_DELTA @ box, box)[0]
    mi = max(abs(e - fn(q + np.eye(len(q), 1, 0) @ box[a:a + 1], box)[0]) for a in range(3)) / max(abs(e), 1.0)
    row = {"energy": e, "max_abs_force": fmax, "determinism_energy_rel": det_e, "determinism_force_scaled": det_f,
           "fd": fd, "translation_rel": abs(e - e_t) / max(abs(e), 1.0), "minimum_image_rel": mi}
    out["conformations"][tag] = row
    print(tag, json.dumps(row), flush=True)
json.dump(out, open(sys.argv[3], "w"), indent=1)
