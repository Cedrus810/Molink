"""#010: CLI behavior — the README one-liner chain must work."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from hamiltonianir.cli import cli

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "m0_demo.json"
POS = ROOT / "examples" / "m0_demo_positions.json"


def run(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def test_validate_ok():
    res = run("validate", DEMO)
    assert res.exit_code == 0, res.output
    assert "OK  m0_demo_water_plus_lj" in res.output
    assert "ir_hash" in res.output


def test_validate_bad_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "0.1", "nope": 1}))
    res = run("validate", bad)
    assert res.exit_code == 1


def test_inspect_flags():
    res = run("inspect", DEMO, "--show-units", "--show-energy-terms")
    assert res.exit_code == 0, res.output
    assert "U = 4 epsilon" in res.output
    assert "kJ/mol" in res.output
    assert "lambda: q in [0.0, 1.0]" in res.output


def test_evaluate_demo():
    res = run("evaluate", DEMO, "--positions", POS,
              "--observables", "energy,forces,dudlambda",
              "--lambda", "q=0.5")
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["lambdas"] == {"q": 0.5}
    assert set(out["term_energies"]) == {"bonds", "lj", "coulomb"}
    assert "dudlambda" in out and "lj" in out["dudlambda"]
    assert len(out["forces"]) == 4


def test_check_demo_passes():
    res = run("check", DEMO, "--positions", POS, "--lambda", "q=0.5")
    assert res.exit_code == 0, res.output
    assert "FAIL" not in res.output


def test_check_with_injected_sign_flip(tmp_path):
    res = run("check", DEMO, "--positions", POS, "--lambda", "q=0.5",
              "--inject-defect", "sign_flip:bonds",
              "--out-dir", tmp_path)
    assert res.exit_code == 1
    assert "FAIL force_gradient_consistency" in res.output
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "fail"
    repro_path = tmp_path / "reproducer_0001.json"
    assert repro_path.exists()

    res2 = run("reproduce", repro_path)
    assert res2.exit_code == 0, res2.output  # failure still reproduces
    assert "reproduced" in res2.output


def test_check_with_injected_unit_defect(tmp_path):
    res = run("check", DEMO, "--positions", POS, "--lambda", "q=0.5",
              "--inject-defect", "unit_dim:bond_k=kJ/mol")
    assert res.exit_code == 1
    assert "FAIL units_consistency" in res.output


def test_full_readme_chain(tmp_path):
    """The README command chain runs end to end on the demo."""
    assert run("validate", DEMO).exit_code == 0
    assert run("inspect", DEMO, "--show-units",
               "--show-energy-terms").exit_code == 0
    assert run("evaluate", DEMO, "--positions", POS,
               "--observables", "energy,forces,dudlambda",
               "--lambda", "q=0.5").exit_code == 0
    out_dir = tmp_path / "evidence"
    res = run("check", DEMO, "--positions", POS, "--lambda", "q=0.5",
              "--out-dir", out_dir)
    assert res.exit_code == 0
    report = json.loads((out_dir / "report.json").read_text())
    assert report["status"] == "pass"
    assert report["precision_policy"] == "float64"
    assert len(report["checks"]) == 5
    assert not list(out_dir.glob("reproducer_*.json"))
