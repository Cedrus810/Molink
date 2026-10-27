#!/usr/bin/env python3
"""Build a small RANDOM-weight MACE model for the MM+MLP load (bench A2).

Performance loads do not need physically meaningful weights — only realistic
compute shape and a valid autograd path (CONSTRUCTION_PLAN P0.5 note).
Physical validation uses the analytic anchors (harmonic / descriptor MLP),
never this model.

Saves a torch-pickled MACE module with attributes openmmml's 'mace' backend
requires: `.parameters()` and `.atomic_numbers` (H=1, O=8 covers water).
Run on any machine with mace-torch; CPU is fine.
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    import torch
    # torch>=2.6 defaults torch.load(weights_only=True); MACE.__init__ loads
    # its own bundled constants.pt which contains plain `slice` objects.
    torch.serialization.add_safe_globals([slice])
    from e3nn.o3 import Irreps
    from mace.modules import MACE, RealAgnosticResidualInteractionBlock
except ImportError as exc:
    print(f"mace-torch + e3nn required ({exc})", file=sys.stderr)
    sys.exit(2)


def build(r_max: float = 6.0, num_interactions: int = 2, channels: int = 32):
    torch.manual_seed(20261025)
    model = MACE(
        r_max=r_max,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=num_interactions,
        num_elements=2,                       # H, O
        hidden_irreps=Irreps(f"{channels}x0e + {channels}x1o"),
        MLP_irreps=Irreps("16x0e"),
        atomic_energies=[0.0, 0.0],
        avg_num_neighbors=8.0,
        atomic_numbers=[1, 8],
        correlation=2,
        gate=torch.nn.functional.silu,
    )
    model = model.to(torch.float64)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "mace_random_small.model"))
    ap.add_argument("--r-max", type=float, default=6.0)
    ap.add_argument("--interactions", type=int, default=2)
    ap.add_argument("--channels", type=int, default=32)
    args = ap.parse_args()

    model = build(args.r_max, args.interactions, args.channels)
    torch.save(model, args.out)

    # self-test: build a water-like graph and run forward+backward on CPU
    from mace import data as mace_data
    from mace.tools import AtomicNumberTable
    import numpy as np
    cfg = mace_data.Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array([(0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.24, 0.927, 0.0)]),
        properties={},
        property_weights={},
    )
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    ad = mace_data.AtomicData.from_config(cfg, z_table=z_table, cutoff=args.r_max)
    # mace 0.3.16: single-config to_dict() lacks batch/head/ptr and is float32
    d = ad.to_dict()
    n = d["positions"].shape[0]
    d["batch"] = torch.zeros(n, dtype=torch.long)
    d["head"] = torch.zeros(n, dtype=torch.long)
    d["ptr"] = torch.tensor([0, n], dtype=torch.long)
    for k, v in d.items():
        if torch.is_tensor(v) and v.is_floating_point():
            d[k] = v.to(torch.float64)
    out = model(d, compute_force=True)
    energy = float(out["energy"].detach())
    forces = out["forces"].detach()
    assert forces.shape == (3, 3), forces.shape
    print(f"wrote {args.out}")
    print(f"self-test: E={energy:.6f} eV, forces shape {tuple(forces.shape)}, "
          f"grad path OK (random weights: values are meaningless, autograd is what matters)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
