"""Demo observable_record plugin (ADR-006): a per-frame record over the
declared 2-atom selection, mixing every output kind.

    build(config) -> fn(positions, box, params, lambdas) -> dict

Outputs: r (quantity, nm) = minimum-image distance; r_angstrom (quantity,
angstrom) = the same in Å; n_within (count) = 1 if r < r_cut else 0;
close (flag) = r < r_cut; note (text, nullable) = None unless close.
Canonical units in (nm); translation invariant by construction.
"""

from __future__ import annotations

import numpy as np


def build(config):
    label = str(config.get("label", "pair"))

    def record(positions, box, params, lambdas):
        q = np.asarray(positions, dtype=np.float64)
        r_vec = q[1] - q[0]
        if box is not None:
            b = np.asarray(box, dtype=np.float64)
            r_vec = r_vec - b * np.round(r_vec / b)
        r = float(np.linalg.norm(r_vec))
        close = bool(r < float(params["r_cut"]))
        return {"r": r, "r_angstrom": r * 10.0, "n_within": int(close),
                "close": close, "note": f"{label} within cut" if close else None}

    return record
