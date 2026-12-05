"""Reference / test methods for the extracted Sidecar worker (molink adaptation, see EXTRACTION.md).

openmm-ES keeps its sampling methods (MetaD / OPES / eABF / string) on its own side; the molink runtime needs
methods to run its regression and the `molink run` demo seam:

  schedule     the openmm-ES ScheduleMethod port (time-scheduled restraint parameters computed in the Sidecar;
               Phase 2 "versioned static / scheduled bias update"). The targets equal the schedule interpolation
               the local SegmentRunner applies, so strict sidecar == local bitwise.
  probe        diagnostic method for protocol tests: its target depends on every sample and on its own state, so a
               RESULT computed from the wrong sample, a sample processed twice or skipped, or a state that was not
               restored all change the output. Not a sampling method.
  round_probe  N-walker round-based deposit method for the multiwalker tests: one hill per walker per round (in
               walker order, like PLUMED WALKERS_MPI), a 2-D grid table per walker in RESULT.parameters, hills in
               hills.jsonl. Lets the tests pin round order / exactly-once / re-attach semantics without porting the
               MetaD math (the openmm-ES tests compare on_round against PLUMED itself; tests/metad).

Config shape (generic worker, see worker.py): a plain dict with cv_names / cv_periods / biases / sidecar. The
`sidecar.method_factory` entry point is `molink.runtime.reference_methods:make_method`.
"""
from __future__ import annotations

import math

GLOBAL_PARAMETERS = ("kappa", "at")


def scheduled_values_from(bias: dict, step: int) -> dict:
    """{global name: value at `step`} for the schedule-driven parameters of one bias dict
    (port of om_sampling BiasSpec.scheduled_values: knots are linearly interpolated; global names are
    <bias>_<param>_<cv>). {} without a schedule."""
    out = {}
    cvs = bias.get("cvs", [])
    for k in GLOBAL_PARAMETERS:
        knots = [kn for kn in bias.get("update_schedule", ()) if k in kn]
        if not knots:
            continue
        if step <= knots[0]["step"]:
            vals = knots[0][k]
        elif step >= knots[-1]["step"]:
            vals = knots[-1][k]
        else:
            j = next(j for j in range(1, len(knots)) if knots[j]["step"] >= step)
            a, b = knots[j - 1], knots[j]
            w = (step - a["step"]) / (b["step"] - a["step"])
            vals = tuple(x + w * (y - x) for x, y in zip(a[k], b[k]))
        for i, cv in enumerate(cvs):
            out[f"{bias['name']}_{k}_{cv}"] = vals[i]
    return out


class ScheduleMethod:
    """Time-scheduled restraint parameters computed in the Sidecar (openmm-ES methods/schedule.py port; the bias
    dicts come straight from the worker config)."""

    def __init__(self, config: dict, options: dict):
        self.biases = [b for b in config.get("biases", []) if b.get("update_schedule")]

    def on_sample(self, sample: dict) -> None:
        pass

    def prepare(self, step: int) -> dict | None:
        if not self.biases:
            return None
        out = {}
        for b in self.biases:
            out.update(scheduled_values_from(b, step))
        return out

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {}

    def load(self, state: dict) -> None:
        pass


class ProbeMethod:
    """Diagnostic method for protocol tests (openmm-ES methods/probe.py port): its target depends on the samples
    and on its own state, so a RESULT computed from the wrong sample, a sample processed twice or skipped, or a
    state that was not restored, all change the output.

    Target at update boundary b (CV_SAMPLE at b with update = true):
        probe_<cv>  = the CV value of the sample at b
        probe_count = number of samples seen so far (including b)
        probe_sum   = running sum of the first CV over those samples
    Not a sampling method; its parameter names are not OpenMM global parameters.
    """

    def __init__(self, config: dict, options: dict):
        self.cv_names = list(config.get("cv_names", []))
        self.count, self.total, self.last = 0, 0.0, None

    def on_sample(self, sample: dict) -> None:
        self.count += 1
        self.total += float(sample["cv"][0])
        self.last = (sample["step"], [float(x) for x in sample["cv"]])

    def prepare(self, step: int) -> dict:
        if self.last is None or self.last[0] != step:
            raise RuntimeError(f"probe: prepare({step}) but the last sample is {self.last}")
        out = {f"probe_{n}": v for n, v in zip(self.cv_names, self.last[1])}
        out.update(probe_count=float(self.count), probe_sum=self.total)
        return out

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"count": self.count, "total": self.total, "last": self.last}

    def load(self, state: dict) -> None:
        self.count, self.total = state["count"], state["total"]
        self.last = None if state["last"] is None else (state["last"][0], list(state["last"][1]))


def _wrap(x: float) -> float:
    return (x + math.pi) % (2 * math.pi) - math.pi


class RoundProbeMethod:
    """One hill per walker per round on a periodic 2-D grid (multiwalker tests; decision D2 semantics). The
    reference the tests compare against is this class run in-process on the same samples, so only determinism and
    the deposit/round order matter, not the physics. hills.jsonl carries
    {step, time_ps, center, height, walker} — the record shape the MetaD hill log keeps."""

    log_names = ("hills",)

    def __init__(self, config: dict, options: dict):
        biases = list(config.get("biases", []))
        b = biases[0] if biases else {}
        self.table_name = b.get("name", "mtd")
        self.sigma = [float(s) for s in b.get("sigma", [0.3, 0.3])]
        self.height = float(b.get("height", 1.0))
        self.bins = [int(v) for v in b.get("grid_bin", [60, 50])]
        self.grid = [[0.0] * self.bins[1] for _ in range(self.bins[0])]
        self.hills = []
        self._new = []

    def on_sample(self, sample: dict) -> None:
        pass

    def on_round(self, members: list, rescale: bool = False) -> None:
        h = self.height / len(members) if rescale else self.height
        for m in members:
            if m.get("initial"):
                continue  # the initial sample is the baseline: no deposition (same rule the MetaD method keeps)
            hill = {"step": m["step"], "center": float(m["cv"][0]), "height": h, "walker": m["walker_id"]}
            self.hills.append(hill)
            self._new.append(dict(hill, time_ps=float(m["sim_time_ps"])))
            self._deposit(float(m["cv"][0]), float(m["cv"][1]), h)

    def _deposit(self, cx: float, cy: float, h: float) -> None:
        for i in range(self.bins[0]):
            x = -math.pi + (i + 0.5) * (2 * math.pi) / self.bins[0]
            for j in range(self.bins[1]):
                y = -math.pi + (j + 0.5) * (2 * math.pi) / self.bins[1]
                dx, dy = _wrap(x - cx), _wrap(y - cy)
                self.grid[i][j] += h * math.exp(-0.5 * ((dx / self.sigma[0]) ** 2 + (dy / self.sigma[1]) ** 2))

    def prepare(self, step: int) -> dict:
        return {self.table_name: self.table_values()}

    def table_values(self) -> list:
        return [v for row in self.grid for v in row]

    def summary(self, target) -> dict:
        return {"hills": len(self.hills)}

    def state(self) -> dict:
        return {"hills": self.hills, "grid": self.grid, "new": self._new}

    def load(self, state: dict) -> None:
        self.hills = [dict(h) for h in state["hills"]]
        self.grid = [list(r) for r in state["grid"]]
        self._new = list(state.get("new", []))

    def new_log_records(self) -> dict:
        out, self._new = self._new, []
        return {"hills": out}


class RoundProbeArrayMethod(RoundProbeMethod):
    """RoundProbeMethod whose table is a 1-D float64 ndarray (2026-11-27 C1: what the om_sampling methods return
    after openmm-ES docs/design_boundary_binary.md); same values bitwise."""

    def table_values(self):
        import numpy as np
        return np.asarray(super().table_values(), dtype=np.float64)


METHODS = {"schedule": ScheduleMethod, "probe": ProbeMethod, "round_probe": RoundProbeMethod,
           "round_probe_np": RoundProbeArrayMethod}
# probe / round_probe: protocol tests only


def make_method(name: str, config, options: dict):
    if name not in METHODS:
        raise ValueError(f"unknown sidecar method {name!r}; known: {sorted(METHODS)}")
    return METHODS[name](config, options)


__all__ = ["METHODS", "make_method", "ScheduleMethod", "ProbeMethod", "RoundProbeMethod",
           "scheduled_values_from", "GLOBAL_PARAMETERS"]
