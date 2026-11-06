"""M4: `molink plan plugin` on MOLINKForce backend task declarations
(docs/MERGE_KOKKOS_PLAN.md §3.3). The fixture mirrors what
`molink_backend_tasks abi.tool_s` prints (tasks + read/write sets, no edges)."""

import json
import os
import shutil
import tempfile
import unittest

from molink.cli import main


def tool_s_graph(task_order=("gather", "module", "scatter")):
    tasks = {
        "gather": {"id": "abi.tool_s/gather", "kind": "compute",
                   "inputs": ["openmm/posq", "openmm/posqCorrection", "openmm/atomIndex"],
                   "outputs": ["abi.tool_s/pos"]},
        "module": {"id": "abi.tool_s/module", "kind": "external",
                   "inputs": ["abi.tool_s/pos", "molink/params"],
                   "outputs": ["abi.tool_s/forces", "abi.tool_s/energy"]},
        "scatter": {"id": "abi.tool_s/scatter", "kind": "compute",
                    "inputs": ["abi.tool_s/forces", "abi.tool_s/energy", "openmm/atomIndex"],
                    "outputs": ["openmm/forces", "openmm/energy"]},
    }
    names = sorted({b for t in tasks.values() for b in t["inputs"] + t["outputs"]})
    owner = lambda b: "openmm" if b.startswith("openmm/") else "runtime" if b.startswith("molink/") else "module"
    return {
        "ir_version": "0.1",
        "buffers": [{"name": b, "dtype": "unspecified", "owner": owner(b), "memory_space": "device"}
                    for b in names],
        "tasks": [dict(tasks[k], device="cuda", module=None) for k in task_order],
        "edges": [],
    }


class TestPlanPlugin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="molink_plugin_plan_")
        self.out = os.path.join(self.tmp, "out")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, graph):
        path = os.path.join(self.tmp, "tasks.json")
        with open(path, "w") as fh:
            json.dump(graph, fh)
        return path

    def _order(self):
        with open(os.path.join(self.out, "order.txt")) as fh:
            return fh.read().split()

    def test_tool_s_chain_from_read_write_sets(self):
        path = self._write(tool_s_graph())
        self.assertEqual(main(["plan", "plugin", path, "--out", self.out]), 0)
        self.assertEqual(self._order(),
                         ["abi.tool_s/gather", "abi.tool_s/module", "abi.tool_s/scatter"])
        with open(os.path.join(self.out, "plan.json")) as fh:
            plan = json.load(fh)
        self.assertEqual(list(plan["streams"]), ["0"])
        self.assertEqual(plan["events"], [])

    def test_order_follows_dependencies_not_declaration_order(self):
        path = self._write(tool_s_graph(("scatter", "module", "gather")))
        self.assertEqual(main(["plan", "plugin", path, "--out", self.out]), 0)
        self.assertEqual(self._order(),
                         ["abi.tool_s/gather", "abi.tool_s/module", "abi.tool_s/scatter"])

    def test_undeclared_buffer_is_rejected_without_writing_order(self):
        graph = tool_s_graph()
        graph["buffers"] = [b for b in graph["buffers"] if b["name"] != "abi.tool_s/pos"]
        path = self._write(graph)
        self.assertEqual(main(["plan", "plugin", path, "--out", self.out]), 1)
        self.assertFalse(os.path.exists(os.path.join(self.out, "order.txt")))


if __name__ == "__main__":
    unittest.main()
