import json
import os
import shutil
import tempfile
import unittest

from molink.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "sdk", "examples", "tool_s", "manifest.yaml")


class TestCliBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="molink_cli_test_")
        self.out = os.path.join(self.tmp, "build")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_build_and_validate_and_replay(self):
        self.assertEqual(main(["build", "--modules", EXAMPLE, "--out", self.out]), 0)
        with open(os.path.join(self.out, "plan.json")) as fh:
            plan = json.load(fh)
        with open(os.path.join(self.out, "graph.json")) as fh:
            graph = json.load(fh)
        self.assertEqual(plan["plan_version"], "0.1")
        self.assertEqual(graph["ir_version"], "0.1")
        self.assertIn("runtime/force_merge", [t["id"] for t in graph["tasks"]])

        self.assertEqual(main(["plan", "validate", os.path.join(self.out, "plan.json"),
                               "--graph", os.path.join(self.out, "graph.json")]), 0)
        self.assertEqual(main(["plan", "replay", os.path.join(self.out, "plan.json")]), 0)

    def test_build_with_profile_moves_task_to_stream_1(self):
        profile = os.path.join(self.tmp, "profile.json")
        with open(profile, "w") as fh:
            json.dump({"tool_s/preprocess": {"cpu_vectorized": 0.001, "native_cuda": 0.01}}, fh)
        self.assertEqual(main(["build", "--modules", EXAMPLE, "--out", self.out,
                               "--profile-json", profile]), 0)
        with open(os.path.join(self.out, "plan.json")) as fh:
            plan = json.load(fh)
        self.assertEqual(plan["variants"]["tool_s/preprocess"], "cpu_vectorized")
        self.assertIn("1", plan["streams"])
        self.assertTrue(plan["events"])

    def test_build_rejects_bad_manifest(self):
        bad = os.path.join(self.tmp, "bad.yaml")
        with open(bad, "w") as fh:
            fh.write("abi_version: '9.9'\nname: x\n")
        self.assertNotEqual(main(["build", "--modules", bad, "--out", self.out]), 0)
        self.assertFalse(os.path.exists(os.path.join(self.out, "plan.json")))

    def test_build_aborts_on_legality_error_without_writing_plan(self):
        import copy
        from molink.manifest import load_manifest
        m = load_manifest(EXAMPLE)
        m["stages"][1]["outputs"].append("forces_s")  # evaluate + forces both write forces_s
        bad = os.path.join(self.tmp, "multi_writer.json")
        with open(bad, "w") as fh:
            json.dump(m, fh)
        rc = main(["build", "--modules", bad, "--out", self.out])
        self.assertNotEqual(rc, 0)
        self.assertFalse(os.path.exists(os.path.join(self.out, "plan.json")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "graph.json")))

    def test_build_legality_error_does_not_overwrite_existing_plan(self):
        import copy
        from molink.manifest import load_manifest
        os.makedirs(self.out, exist_ok=True)
        plan_path = os.path.join(self.out, "plan.json")
        sentinel = '{"plan_version": "0.1", "keep": true}'
        with open(plan_path, "w") as fh:
            fh.write(sentinel)
        m = load_manifest(EXAMPLE)
        m["stages"][1]["outputs"].append("forces_s")
        bad = os.path.join(self.tmp, "multi_writer.json")
        with open(bad, "w") as fh:
            json.dump(m, fh)
        self.assertNotEqual(main(["build", "--modules", bad, "--out", self.out]), 0)
        with open(plan_path) as fh:
            self.assertEqual(fh.read(), sentinel)

    def test_inspect_bad_manifest_fails(self):
        bad = os.path.join(self.tmp, "bad.yaml")
        with open(bad, "w") as fh:
            fh.write("abi_version: '0.1'\nname: x\nversion: '0.1'\n")
        self.assertNotEqual(main(["module", "inspect", bad]), 0)

    def test_inspect_example_succeeds(self):
        self.assertEqual(main(["module", "inspect", EXAMPLE]), 0)


if __name__ == "__main__":
    unittest.main()
