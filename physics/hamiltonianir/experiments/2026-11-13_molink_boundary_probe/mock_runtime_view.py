"""Mock runtime-side consumer of the boundary contract (2026-11-13,
exploratory — NOT product code, NOT MOLINK code).

Reads `molink_facing_contract.json` the way a MOLINK-shaped runtime
would and prints the split it sees:

  - the verified physics inventory it RECEIVES (facts, one per term),
  - the constraints it must OBEY (displacement, single-count channels,
    reporting-only roles),
  - the decisions that still belong to IT (ordering, placement,
    versions) — deliberately absent from the contract.

This is a printed walk-through, not a scheduler: no ordering, device
or stream decisions are made here. Its only purpose is to show that
the contract is sufficient to START scheduling from — and that the
schedule itself stays on the runtime side of the boundary.

    PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
    $PY experiments/2026-11-13_molink_boundary_probe/mock_runtime_view.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "molink_facing_contract.json"


def main() -> None:
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))

    print("=" * 72)
    print("MOCK RUNTIME VIEW — boundary contract consumer (no scheduling)")
    print("=" * 72)

    sysd = c["system"]
    print(f"\nworkload       : {sysd['name']}  "
          f"({sysd['n_particles']} particles, {sysd['boundary']['type']})")
    print(f"content hash   : {sysd['content_hash'][:16]}…")
    print(f"lambda state   : {sysd['lambda_parameters']} = "
          f"{sysd['lambda_values_used']}")

    print("\n-- received: verified physics inventory "
          "(facts, not schedules) " + "-" * 16)
    displaced = set(c["composition"]["displaced_terms"])
    for t in c["terms"]:
        src = t["source"]
        flag = "  [DISPLACED — must not be scheduled]" if t["term"] in displaced else ""
        print(f"  {t['term']:<32} {src:<7} channel={t['energy_channel']:<14}"
              f" forces={'yes' if t['provides_forces'] else 'no ':<3}"
              f" role={t['role_in_hamiltonian']:<12}"
              f" diff={t['differentiability']}{flag}")

    print("\n-- received: verification anchors (what was PROVEN, by whom)")
    chk = c["verification_anchors"]
    d = chk["replacement_differential_check"]
    print(f"  differential : {d['plugin']} vs native {d['native_term']}: "
          f"|dE| = {d['abs_delta']:.3e}")
    for a in chk["plugins"]:
        worst = max((v for v in a["measured"].values()
                     if isinstance(v, (int, float))), default=0.0)
        print(f"  admission    : {a['tolerance_policy_id']} verdict="
              f"{a['verdict']} worst measured={worst:.3e}")

    print("\n-- must OBEY (constraints carried by physics facts) " + "-" * 12)
    for k in c["constraints_for_the_runtime"]:
        target = k.get("term") or k.get("channel")
        print(f"  {k['constraint']:<24} {target}: {k['reason'] or '-'}")

    print("\n-- still MINE (deliberately absent from the contract) " + "-" * 12)
    for item in c["boundary_protocol"]["runtime_decides"]:
        print(f"  {item}")

    print("\nMOCK — nothing above is an execution decision. The contract is "
          "sufficient to START\nscheduling from; the schedule itself stays "
          "on the runtime side of the boundary.")


if __name__ == "__main__":
    main()
