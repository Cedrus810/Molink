#!/usr/bin/env python3
"""Build the scripted harmonic PyTorch model used by bench variants A/B.

Produces bench/models/harmonic_scripted.pt (torch.jit.script module with the
same physics as sdk/examples/tool_s: E = 0.5 k |r - r0|^2, forces via
autograd inside openmm-torch). Requires torch; run on any machine with torch
(no GPU needed for export).
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    print(f"torch required for export ({exc})", file=sys.stderr)
    sys.exit(2)


class HarmonicForce(nn.Module):
    def __init__(self, k: float = 100.0):
        super().__init__()
        self.k = float(k)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        # openmm-torch 1.5 calls model(positions); box is only passed when
        # TorchForce.setUsesPeriodicBoundaryConditions(True) — harmonic
        # doesn't need it.
        return 0.5 * self.k * (positions ** 2).sum()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "harmonic_scripted.pt"))
    ap.add_argument("--k", type=float, default=100.0)
    args = ap.parse_args()
    model = HarmonicForce(args.k)
    scripted = torch.jit.script(model)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    scripted.save(args.out)
    # self-check: scripted forward matches eager on CPU
    p = torch.randn(64, 3)
    e_eager = model(p)
    e_script = scripted(p)
    assert torch.allclose(e_eager, e_script), "scripted model diverges from eager"
    print(f"wrote {args.out} (k={args.k}, E[64x3 randn]={float(e_script):.4f} kJ/mol, script==eager)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
