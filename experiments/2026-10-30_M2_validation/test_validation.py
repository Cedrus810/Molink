"""Offline evidence/entrypoint checks; no OpenMM, build, or GPU workload."""

from pathlib import Path
import os
import subprocess
import tempfile
import unittest

from compare_logs import compare


HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "2026-10-29_M1_kokkos_snapshot/test_kokkos_force_cuda.txt"


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.baseline = M1.read_text()
        # This is a parser fixture, never evidence that M2 actually passed.
        self.fixture = self.baseline.replace("OpenMMKokkos", "OpenMMMOLINK").replace(
            "CalcKokkosForce", "CalcMOLINKForce"
        )

    def check_cuda(self, candidate):
        return compare(self.baseline, candidate, "test_kokkos_force_cuda", 83)

    def test_renames_and_diagnostic_changes(self):
        self.assertEqual(self.check_cuda(self.fixture.replace("4.796e-03", "4.800e-03")), 83)

    def test_missing_case(self):
        candidate = self.fixture.replace("  [PASS] initial energy-only == both (|dE| 0.000000)\n", "", 1)
        with self.assertRaises(ValueError):
            self.check_cuda(candidate)

    def test_wrong_section_or_step_count(self):
        for before, after in (("[mixed, vacuum]", "[mixed, other]"), ("after 500 steps", "after 501 steps")):
            with self.subTest(after=after), self.assertRaises(ValueError):
                self.check_cuda(self.fixture.replace(before, after, 1))

    def test_failure_despite_success_footer(self):
        with self.assertRaises(ValueError):
            self.check_cuda(self.fixture.replace("[PASS] initial both energy", "[FAIL] initial both energy", 1))

    def test_truncated_or_nonzero_exit(self):
        for candidate in (self.fixture.split("== test_kokkos_force_cuda:")[0],
                          self.fixture.replace("test exit=0", "test exit=7")):
            with self.subTest(candidate=candidate[-80:]), self.assertRaises(ValueError):
                self.check_cuda(candidate)

    def test_reference_diagnostic_suffixes(self):
        before = "[parameter update]\n[PASS] doubled k changes energy (1.0 -> 2.0)\n== test_kokkos_force: OK (0 failures)\n"
        after = before.replace("1.0 -> 2.0", "3.0 -> 4.0")
        self.assertEqual(compare(before, after, "test_kokkos_force"), 1)

    def test_runner_requires_explicit_mode(self):
        result = subprocess.run(["bash", str(HERE / "run_m2.sh")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("No action is taken without a mode", result.stdout)
        result = subprocess.run(["bash", str(HERE / "run_m2.sh"), "invalid"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)

    def test_cuda_stops_before_activation_when_busy_or_query_fails(self):
        for body, expected in (("exit 9", 9), (
            'if [[ "$*" == *query-compute-apps* ]]; then echo 123; else echo 0; fi', 1
        )):
            with self.subTest(body=body), tempfile.TemporaryDirectory() as tmp:
                probe = Path(tmp) / "nvidia-smi"
                probe.write_text("#!/usr/bin/env bash\n" + body + "\n")
                probe.chmod(0o755)
                env = dict(os.environ, PATH=tmp + ":/usr/bin:/bin", LD_PRELOAD="", M2_GPU="0", M2_JOBS="2")
                result = subprocess.run(["bash", str(HERE / "run_m2.sh"), "cuda"],
                                        env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                self.assertNotIn("Results:", result.stdout)


if __name__ == "__main__":
    unittest.main()
