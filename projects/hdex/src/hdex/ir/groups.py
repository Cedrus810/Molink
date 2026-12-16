"""Atom groups: every atom belongs to exactly one group (plan Task 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ..errors import GroupError


@dataclass(frozen=True)
class GroupMap:
    names: tuple[str, ...]  # group names; order = group index
    atom_group: np.ndarray = field(repr=False)  # int32[n_atoms]

    def __post_init__(self):
        ag = np.asarray(self.atom_group, dtype=np.int32)
        ag.setflags(write=False)
        object.__setattr__(self, "atom_group", ag)
        if len(set(self.names)) != len(self.names):
            raise GroupError("HDX-GRP-001", f"duplicate group names {self.names}")
        if ag.size and (ag.min() < 0 or ag.max() >= len(self.names)):
            raise GroupError("HDX-GRP-001", "atom_group index out of range")

    @property
    def n_atoms(self) -> int:
        return int(self.atom_group.size)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise GroupError("HDX-GRP-001", f"unknown group {name!r}; groups are {self.names}") from None

    def atoms(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.atom_group == self.index(name))

    def group_of(self, atom: int) -> str:
        return self.names[int(self.atom_group[atom])]

    def sort_groups(self, groups) -> tuple[str, ...]:
        """Distinct groups, sorted by group index."""
        return tuple(sorted(set(groups), key=self.index))

    @classmethod
    def from_selections(
        cls,
        topology,
        selections: Mapping[str, Sequence[int]] | None = None,
        rest: str = "R",
        residues: Mapping[str, Sequence[int]] | None = None,
        n_atoms: int | None = None,
    ) -> "GroupMap":
        """Build groups from atom indices and/or residue indices (both may be non-contiguous).

        ``topology`` may be None when only atom selections are given; then ``n_atoms`` is required.
        Unselected atoms go to group ``rest`` (appended last, only if non-empty).
        """
        selections = dict(selections or {})
        residues = dict(residues or {})
        if topology is not None:
            n = topology.getNumAtoms()
            res_atoms = [[a.index for a in r.atoms()] for r in topology.residues()]
        else:
            if residues:
                raise GroupError("HDX-GRP-001", "residue selections need a topology")
            if n_atoms is None:
                raise GroupError("HDX-GRP-001", "n_atoms is required without a topology")
            n = int(n_atoms)
            res_atoms = []
        names: list[str] = []
        members: dict[str, set[int]] = {}
        for name in list(selections) + [r for r in residues if r not in selections]:
            names.append(name)
            s: set[int] = set()
            for a in selections.get(name, ()):
                a = int(a)
                if not 0 <= a < n:
                    raise GroupError("HDX-GRP-001", f"group {name!r}: atom {a} out of range [0, {n})")
                s.add(a)
            for r in residues.get(name, ()):
                r = int(r)
                if not 0 <= r < len(res_atoms):
                    raise GroupError("HDX-GRP-001", f"group {name!r}: residue {r} out of range")
                s.update(res_atoms[r])
            members[name] = s
        if rest in members:
            raise GroupError("HDX-GRP-001", f"rest group name {rest!r} is also an explicit group")
        atom_group = np.full(n, -1, dtype=np.int32)
        owner: dict[int, str] = {}
        overlaps: dict[int, list[str]] = {}
        for gi, name in enumerate(names):
            for a in members[name]:
                if a in owner:
                    overlaps.setdefault(a, [owner[a]]).append(name)
                else:
                    owner[a] = name
                    atom_group[a] = gi
        if overlaps:
            items = sorted(overlaps.items())
            shown = ", ".join(f"atom {a} in {g}" for a, g in items[:20])
            more = f" (+{len(items) - 20} more)" if len(items) > 20 else ""
            raise GroupError("HDX-GRP-001", f"{len(items)} atoms selected by more than one group: {shown}{more}")
        for name in names:
            if not members[name]:
                raise GroupError("HDX-GRP-001", f"group {name!r} is empty")
        left = atom_group < 0
        if left.any():
            names.append(rest)
            atom_group[left] = len(names) - 1
        return cls(tuple(names), atom_group)
