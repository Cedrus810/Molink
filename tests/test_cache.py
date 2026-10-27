import json
import os
import shutil
import tempfile
import unittest

from molink import cache as cache_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE_DIR = os.path.join(ROOT, "sdk", "examples", "tool_s")


class TestCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="molink_cache_test_")
        self.old_env = os.environ.get("MOLINK_CACHE")
        os.environ["MOLINK_CACHE"] = os.path.join(self.tmp, "cache")

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("MOLINK_CACHE", None)
        else:
            os.environ["MOLINK_CACHE"] = self.old_env
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_compute_key_stable_and_content_sensitive(self):
        k1 = cache_mod.compute_key(MODULE_DIR)
        k2 = cache_mod.compute_key(MODULE_DIR)
        self.assertEqual(k1["key"], k2["key"])
        self.assertEqual(k1["name"], "tool_s")
        # touch a file -> different key
        with open(os.path.join(MODULE_DIR, "reference.py"), "a") as fh:
            fh.write("\n# key probe\n")
        try:
            k3 = cache_mod.compute_key(MODULE_DIR)
            self.assertNotEqual(k1["key"], k3["key"])
        finally:
            with open(os.path.join(MODULE_DIR, "reference.py")) as fh:
                text = fh.read()
            with open(os.path.join(MODULE_DIR, "reference.py"), "w") as fh:
                fh.write(text.replace("\n# key probe\n", ""))
        self.assertEqual(cache_mod.compute_key(MODULE_DIR)["key"], k1["key"])

    def test_arch_changes_key(self):
        a = cache_mod.compute_key(MODULE_DIR, arch="sm_86")["key"]
        b = cache_mod.compute_key(MODULE_DIR, arch="sm_89")["key"]
        self.assertNotEqual(a, b)

    def test_install_list_invalidate_roundtrip(self):
        entry = cache_mod.install(MODULE_DIR, arch="sm_89")
        self.assertEqual(entry["name"], "tool_s")
        self.assertTrue(os.path.isdir(entry["path"]))
        entries = cache_mod.list_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(cache_mod.invalidate("tool_s"), 1)
        self.assertEqual(cache_mod.list_entries(), [])
        # invalidating a missing name is a no-op
        self.assertEqual(cache_mod.invalidate("does_not_exist"), 0)

    def test_install_rejects_invalid_manifest(self):
        bad = os.path.join(self.tmp, "bad_module")
        os.makedirs(bad)
        with open(os.path.join(bad, "manifest.json"), "w") as fh:
            json.dump({"abi_version": "9.9", "name": "bad"}, fh)
        with self.assertRaises(ValueError):
            cache_mod.install(bad)


if __name__ == "__main__":
    unittest.main()
