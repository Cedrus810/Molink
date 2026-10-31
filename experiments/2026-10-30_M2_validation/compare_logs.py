"""Compare test coverage and verdicts, not floating-point diagnostic values."""

from __future__ import annotations

import argparse
from pathlib import Path
import re


def cases(text: str, test: str) -> list[tuple[str, str]]:
    if not re.search(rf"^== {re.escape(test)}: OK \(0 failures\)$", text, re.M):
        raise ValueError(f"{test}: missing successful completion summary")
    if "[FAIL]" in text or re.search(r"^test exit=(?!0$)", text, re.M):
        raise ValueError(f"{test}: failure in log")
    section = ""
    result = []
    for line in text.splitlines():
        line = line.strip()
        match = re.fullmatch(r"\[PASS\] (.+)", line)
        if match:
            label = match[1].replace("OpenMMKokkos", "OpenMMMOLINK").replace(
                "CalcKokkosForce", "CalcMOLINKForce"
            )
            # Only strip known diagnostic suffixes; retain section, step count,
            # force-group labels, and '(control)' as part of test identity.
            label = re.split(
                r" (?:\((?:rel |maxabs |max\||\|dE\||\|diff\||dual=|[-+]?\d)|kokkos=|max\|dx\|)",
                label, maxsplit=1,
            )[0]
            result.append((section, label))
        elif line.startswith("[") and line.endswith("]"):
            section = line
    if not result:
        raise ValueError(f"{test}: no test cases")
    return result


def compare(baseline: str, candidate: str, test: str, expected: int | None = None) -> int:
    before, after = cases(baseline, test), cases(candidate, test)
    if expected is not None and (len(before) != expected or len(after) != expected):
        raise ValueError(f"expected {expected} cases, got {len(before)} / {len(after)}")
    if before != after:
        raise ValueError("test sections, names, count, or order differ from baseline")
    return len(after)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--test", required=True)
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    try:
        count = compare(args.baseline.read_text(), args.candidate.read_text(), args.test, args.expected)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    print(f"PASS: {count} cases match baseline sections and names; all test verdicts PASS")
    print("Diagnostic error values are retained in raw logs, not compared here.")


if __name__ == "__main__":
    main()
