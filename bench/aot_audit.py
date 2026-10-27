#!/usr/bin/env python3
"""AOTInductor dependency audit (HANDOFF T6, ARCH §7 evidence).

Exports the anchor-2 MLP (same golden weights as sdk/examples/mlp_anchor) via
AOTInductor to a .pt2 package, extracts the compiled .so, and records its
dynamic-link dependencies. Purpose: empirically test ARCH §7's claim that
"No Python runtime" does NOT mean "No LibTorch" — the audit table in
docs/AOT_DEPENDENCY_AUDIT.md is built from this script's JSON output.

CPU-only export/load is sufficient for the dependency argument.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "sdk", "examples", "mlp_anchor"))
from reference import HIDDEN, K, weights  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


class AnchorMLP(torch.nn.Module):  # type: ignore[name-defined]
    """Anchor-2 network as a module (weights copied from the golden numpy set)."""

    def __init__(self):
        super().__init__()
        w = weights()
        self.ref_points = torch.nn.Parameter(
            torch.tensor(w["ref_points"]), requires_grad=False)
        self.W1 = torch.nn.Parameter(torch.tensor(w["W1"]))
        self.b1 = torch.nn.Parameter(torch.tensor(w["b1"]))
        self.W2 = torch.nn.Parameter(torch.tensor(w["W2"]))
        self.b2 = torch.nn.Parameter(torch.tensor(w["b2"]))
        self.W3 = torch.nn.Parameter(torch.tensor(w["W3"]))
        self.b3 = torch.nn.Parameter(torch.tensor(w["b3"]))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        EPS = 1e-12
        d = torch.sqrt(((pos[:, None, :] - self.ref_points[None]) ** 2).sum(-1) + EPS)
        h1 = torch.tanh(d @ self.W1 + self.b1)
        h2 = torch.tanh(h1 @ self.W2 + self.b2)
        return (h2 @ self.W3 + self.b3).sum()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join("build", "aot_audit"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = AnchorMLP().to(torch.float64).eval()
    example = torch.randn(24, 3, dtype=torch.float64)

    # numeric equivalence gate BEFORE export: module vs numpy golden
    from reference import energy_forces_numpy
    pos = np.random.default_rng(7).uniform(0.05, 2.1, size=(24, 3))
    e_np, _ = energy_forces_numpy(pos)
    with torch.no_grad():
        e_mod = float(model(torch.tensor(pos)))
    assert abs(e_np - e_mod) < 1e-9 * max(1.0, abs(e_np)), (e_np, e_mod)
    print(f"module==numpy golden: E={e_mod:.9f} kJ/mol OK")

    ep = torch.export.export(model, (example,))
    pkg = os.path.join(args.out_dir, "anchor2.pt2")
    torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
    print(f"wrote {pkg} ({os.path.getsize(pkg)} bytes)")

    # extract the compiled .so from the pt2 (zip) package and ldd it
    so_path = None
    with zipfile.ZipFile(pkg) as zf:
        for name in zf.namelist():
            if name.endswith(".so"):
                so_path = os.path.join(args.out_dir, os.path.basename(name))
                with open(so_path, "wb") as fh:
                    fh.write(zf.read(name))
                break
    if so_path is None:
        print("no .so inside package; aborting audit", file=sys.stderr)
        return 1
    print(f"extracted {so_path}")

    ldd = subprocess.run(["ldd", so_path], capture_output=True, text=True).stdout
    deps = []
    for line in ldd.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "=>":
            deps.append({"lib": parts[0], "resolved": parts[2] if parts[2] != "not" else "NOT FOUND"})
    libtorch = [d for d in deps if "torch" in d["lib"]]
    libpython = [d for d in deps if "python" in d["lib"]]

    sizes = {d["lib"]: os.path.getsize(d["resolved"]) for d in deps
             if d["resolved"] != "NOT FOUND" and os.path.exists(d["resolved"])}

    result = {
        "package": pkg, "so": so_path,
        "n_deps": len(deps),
        "libtorch_deps": libtorch,
        "libpython_deps": libpython,
        "deps": deps, "sizes_bytes": sizes,
        "torch_version": torch.__version__,
        "verdict_python_needed": bool(libpython),
        "verdict_libtorch_needed": bool(libtorch),
    }
    out_json = os.path.join(args.out_dir, "aot_dependency_audit.json")
    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {out_json}")
    print(f"verdict: needs python? {result['verdict_python_needed']}; "
          f"needs libtorch? {result['verdict_libtorch_needed']} ({len(libtorch)} torch libs)")
    for d in libtorch:
        print(f"  {d['lib']} -> {d['resolved']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
