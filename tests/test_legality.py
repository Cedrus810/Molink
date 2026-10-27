import os
import unittest

from molink.ir import Buffer, Graph, Task, combine, from_manifest
from molink.legality import check
from molink.manifest import load_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "sdk", "examples", "tool_s", "manifest.yaml")


def example_pair():
    m = load_manifest(EXAMPLE)
    g = from_manifest(m)
    return m, combine([g])


class TestLegality(unittest.TestCase):
    def test_example_passes_and_inserts_derived_raw(self):
        m, g = example_pair()
        rep = check(g, {"tool_s": m})
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.demoted_to_opaque, [])
        # forces -> force_merge order must exist (derived RAW from buffer flow)
        self.assertIn(("tool_s/forces", "runtime/force_merge"), {(e.src, e.dst) for e in rep.graph.edges})

    def test_missing_side_effect_contract_demotes(self):
        m, g = example_pair()
        m = dict(m)
        m = {**m, "side_effects": {"atom_order": "x"}}  # incomplete
        rep = check(g, {"tool_s": m})
        self.assertEqual(rep.demoted_to_opaque, ["tool_s"])
        # demoted module tasks are non-reorderable
        self.assertTrue(all(t.opaque for t in rep.graph.tasks.values() if t.module == "tool_s"))

    def test_missing_manifest_is_error(self):
        m, g = example_pair()
        rep = check(g, {})  # no manifests provided
        self.assertFalse(rep.ok)
        self.assertEqual(rep.demoted_to_opaque, ["tool_s"])

    def test_multi_writer_without_waw_is_error(self):
        g = Graph()
        g.add_buffer(Buffer(name="f", owner="module"))
        g.add_task(Task(id="w1", outputs=["f"], module="a"))
        g.add_task(Task(id="w2", outputs=["f"], module="b"))
        rep = check(g, {})
        self.assertFalse(rep.ok)
        self.assertTrue(any("G2" in d.rule for d in rep.errors))

    def test_no_reschedule_chains_module_tasks(self):
        m, g = example_pair()
        m2 = dict(m)
        m2["scheduling"] = {**m["scheduling"], "allow_global_reschedule": False}
        rep = check(g, {"tool_s": m2})
        edges = {(e.src, e.dst, e.type) for e in rep.graph.edges}
        # module task order comes from topo order; chain must be connected
        topo = [t for t in g.topo_order() if t.startswith("tool_s/")]
        for a, b in zip(topo, topo[1:]):
            self.assertIn((a, b, "EVENT"), edges)

    def test_input_graph_not_mutated(self):
        m, g = example_pair()
        n_edges = len(g.edges)
        check(g, {"tool_s": m})
        self.assertEqual(len(g.edges), n_edges)  # augmentation happens on a copy

    def test_task_cannot_write_readonly_openmm_buffer(self):
        # F5 repro: a task listing openmm-owned read-only positions as output
        # must be rejected before build, not silently accepted.
        g = Graph()
        g.add_buffer(Buffer(name="positions", owner="openmm"))
        g.add_task(Task(id="overwrite", outputs=["positions"], module="tool_s"))
        rep = check(g, {"tool_s": load_manifest(EXAMPLE)})
        self.assertFalse(rep.ok, rep.summary())
        self.assertTrue(any("G4" in d.rule for d in rep.errors), rep.summary())

    def test_task_cannot_read_writeonly_buffer(self):
        g = Graph()
        g.add_buffer(Buffer(name="f", owner="module"))
        g.add_task(Task(id="reader", inputs=["f"], module="tool_s"))
        m = load_manifest(EXAMPLE)
        m["buffers"]["f"] = {"owner": "module", "access": "write", "location": "device"}
        rep = check(g, {"tool_s": m})
        self.assertFalse(rep.ok, rep.summary())
        self.assertTrue(any("G4" in d.rule for d in rep.errors), rep.summary())

    def test_task_cannot_write_undeclared_external_buffer(self):
        g = Graph()
        g.add_buffer(Buffer(name="staging", owner="runtime"))
        g.add_task(Task(id="w", outputs=["staging"], module="tool_s"))
        rep = check(g, {"tool_s": load_manifest(EXAMPLE)})
        self.assertFalse(rep.ok, rep.summary())
        self.assertTrue(any("G4" in d.rule for d in rep.errors), rep.summary())

    def test_combine_rejects_incompatible_shared_buffer_decls(self):
        # Shared external buffers must agree on owner/location; first-come-
        # wins would silently hide a contract conflict.
        m1 = load_manifest(EXAMPLE)
        g1 = from_manifest(m1)
        m2 = dict(m1)
        m2 = {**m2, "name": "tool_s2"}
        m2["buffers"] = {**m1["buffers"], "positions": {"owner": "runtime", "access": "read",
                                                        "location": "device"}}
        g2 = from_manifest(m2)
        with self.assertRaises(ValueError):
            combine([g1, g2])


if __name__ == "__main__":
    unittest.main()
