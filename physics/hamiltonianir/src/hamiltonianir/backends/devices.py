"""Device abstraction and placement interface (infrastructure batch).

Research plan WP5: "对多 GPU/CPU-GPU 划分仅保留可扩展接口" — this module
IS that interface: device enumeration, a placement-plan vocabulary, a
working single-device strategy, and a multi-device strategy that refuses
with HI-CAP-005 instead of pretending. Real partitioning (sharding,
CPU-GPU term splits, stream scheduling) is M5 work built ON these types.

Per-backend device knobs that already exist:
  - OpenMMBackend(platform_name=...) — CPU / Reference / CUDA-if-built
  - JAXBackend(device=...) — validated against jax.devices()
  - NumPy reference is host-only by definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from hamiltonianir.errors import UnsupportedFeatureError
from hamiltonianir.mir.graph import MIRGraph

__all__ = [
    "Device",
    "DevicePlan",
    "MultiDevicePlacement",
    "PlacementStrategy",
    "SingleDevicePlacement",
    "available_devices",
    "validate_plan",
]


@dataclass(frozen=True)
class Device:
    device_id: str      # e.g. "cpu:0", "cuda:0", "openmm:CPU"
    kind: str           # "cpu" | "cuda" | "platform"
    backend_hint: str   # "jax" | "openmm" | "host"


def available_devices() -> list[Device]:
    devices = [Device("host", "cpu", "host")]
    try:
        import jax
        devices += [Device(str(d), "cuda" if d.device_kind == "gpu" else
                           "cpu", "jax")
                    for d in jax.devices()]
    except ImportError:
        pass
    try:
        import openmm
        names = {p for p in ("Reference", "CPU", "CUDA", "OpenCL")
                 if openmm.Platform.getNumPlatforms() > 0 and
                 any(openmm.Platform.getPlatform(i).getName() == p
                     for i in range(openmm.Platform.getNumPlatforms()))}
        devices += [Device(f"openmm:{n}", "platform", "openmm")
                    for n in sorted(names)]
    except ImportError:
        pass
    return devices


@dataclass(frozen=True)
class DevicePlan:
    """term/node name -> device_id. Complete plans cover every terminal
    node of the graph."""
    assignments: dict[str, str]

    def to_json_dict(self) -> dict:
        return {"assignments": dict(self.assignments)}


def validate_plan(plan: DevicePlan, devices: list[Device],
                  graph: MIRGraph) -> None:
    known = {d.device_id for d in devices}
    terminal = {k.term_name for k in graph.pair_kernels}
    for name, dev in plan.assignments.items():
        if dev not in known:
            raise UnsupportedFeatureError(
                f"placement references unknown device {dev!r}",
                code="HI-CAP-005")
        if name not in terminal and not name.startswith("lambda:"):
            raise UnsupportedFeatureError(
                f"placement references unknown node {name!r}",
                code="HI-CAP-005")
    missing = terminal - set(plan.assignments)
    if missing:
        raise UnsupportedFeatureError(
            f"placement incomplete; unassigned terminals: {sorted(missing)}",
            code="HI-CAP-005")


class PlacementStrategy(Protocol):
    def plan(self, graph: MIRGraph, devices: list[Device]) -> DevicePlan:
        ...


class SingleDevicePlacement:
    """Working default: every terminal node on one device."""

    def __init__(self, device_id: str | None = None):
        self.device_id = device_id

    def plan(self, graph: MIRGraph, devices: list[Device]) -> DevicePlan:
        target = self.device_id or devices[0].device_id
        if target not in {d.device_id for d in devices}:
            raise UnsupportedFeatureError(
                f"device {target!r} not in available set",
                code="HI-CAP-005")
        return DevicePlan({k.term_name: target
                           for k in graph.pair_kernels})


class MultiDevicePlacement:
    """Interface-preserving refusal: partitioning across devices changes
    accumulation order and needs an error model (M5). Refuse, never
    pretend."""

    def plan(self, graph: MIRGraph, devices: list[Device]) -> DevicePlan:
        raise UnsupportedFeatureError(
            "multi-device placement is an interface-only extension point; "
            "partitioning changes float accumulation order and requires "
            "the M5 error model (research plan WP5)",
            code="HI-CAP-005")
