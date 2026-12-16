"""Interaction channels (plan Task 1)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ChannelKind(Enum):
    BOND = 0
    ANGLE = 1
    TORSION = 2
    ELEC = 3  # PME electrostatics; every exception pair is an excluded pair here
    EXC_ELEC = 4  # exceptions with chargeProd != 0 (1-4 etc.)
    LJ_REP = 5  # cutoff LJ, WCA repulsive part (switching included)
    LJ_ATTR = 6  # cutoff LJ, WCA attractive part (switching included)
    EXC_LJ = 7  # exceptions with epsilon != 0
    LJ_DISP = 8  # dispersion correction (constant in NVT; only to restore the energy)

    def __lt__(self, other):
        if not isinstance(other, ChannelKind):
            return NotImplemented
        return self.value < other.value


PAIR_KINDS = (ChannelKind.ELEC, ChannelKind.LJ_REP, ChannelKind.LJ_ATTR, ChannelKind.LJ_DISP)
EXCEPTION_KINDS = (ChannelKind.EXC_ELEC, ChannelKind.EXC_LJ)
BONDED_KINDS = (ChannelKind.BOND, ChannelKind.ANGLE, ChannelKind.TORSION)


@dataclass(frozen=True, order=True)
class ChannelKey:
    kind: ChannelKind
    groups: tuple[str, ...]  # sorted by group index; pair channels: 1 or 2 groups

    def __str__(self) -> str:
        return f"{self.kind.name}[{','.join(self.groups)}]"


class ChannelRegistry:
    def __init__(self, keys):
        keys = tuple(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate channel keys")
        self.keys: tuple[ChannelKey, ...] = keys
        self._index = {k: i for i, k in enumerate(keys)}

    def index(self, key: ChannelKey) -> int:
        try:
            return self._index[key]
        except KeyError:
            raise KeyError(f"channel {key} not in registry") from None

    def __len__(self) -> int:
        return len(self.keys)

    def __iter__(self):
        return iter(self.keys)

    def __contains__(self, key) -> bool:
        return key in self._index

    def of_kind(self, kind: ChannelKind) -> tuple[ChannelKey, ...]:
        return tuple(k for k in self.keys if k.kind is kind)
