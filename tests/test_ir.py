import os
import unittest

from molink.ir import Buffer, CycleError, Graph, Task, Variant, combine, from_manifest
from molink.manifest import load_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "sdk", "examples", "tool_s", "manifest.yaml")


def toy_graph() -> Graph:
    g = Graph()
    g.add_buffer(Buffer(name="pos", owner="openmm"))
    g.add_buffer(Buffer(name="nb", owner="runtime"))
    g.add_buffer(Buffer(name="desc", owner="module"))
    g.add_buffer(Buffer(name="e", owner="module"))
    g.add_buffer(Buffer(name="f", owner="module"))
    g.add_task(Task(id="t_neighbor", inputs=["pos"], outputs=["nb"], module="m"))
    g.add_task(Task(id="t_forward", inputs=["nb"], outputs=["desc", "e"], module="m"))
    g.add_task(Task(id="t_backward", inputs=["desc"], outputs=["f"], module="m"))
    g.add_edge("t_neighbor", "t_forward", "EVENT")
    g.add_edge("t_forward", "t_backward", "EVENT")
    return g


class TestGraph(unittest.TestCase):
    def test_topo_order_respects_edges(self):
        order = toy_graph().topo_order()
        self.assertLess(order.index("t_neighbor"), order.index("t_forward"))
        self.assertLess(order.index("t_forward"), order.index("t_backward"))

    def test_cycle_raises(self):
        g = toy_graph()
        g.add_edge("t_backward", "t_neighbor", "EVENT")
        with self.assertRaises(CycleError):
            g.topo_order()

    def test_derived_raw_pairs(self):
        g = Graph()
        g.add_buffer(Buffer(name="x", owner="module"))
        g.add_task(Task(id="a", outputs=["x"]))
        g.add_task(Task(id="b", inputs=["x"]))
        self.assertEqual(g.derived_raw_pairs(), [("a", "b")])
        g.add_edge("a", "b", "RAW")
        self.assertEqual(g.derived_raw_pairs(), [])

    def test_json_round_trip(self):
        g = toy_graph()
        g.tasks["t_forward"].variants.append(Variant(id="v1", device="cuda", cost_hint=0.5))
        data = g.to_json()
        g2 = Graph.from_json(data)
        self.assertEqual(set(g2.tasks), set(g.tasks))
        self.assertEqual({(e.src, e.dst, e.type) for e in g2.edges},
                         {(e.src, e.dst, e.type) for e in g.edges})
        self.assertEqual(g2.to_json(), data)

    def test_add_edge_validates_endpoints(self):
        with self.assertRaises(ValueError):
            toy_graph().add_edge("t_neighbor", "nope")


class TestLowering(unittest.TestCase):
    def test_from_manifest_structure(self):
        m = load_manifest(EXAMPLE)
        g = from_manifest(m)
        self.assertEqual(set(g.tasks), {"tool_s/preprocess", "tool_s/evaluate", "tool_s/forces"})
        self.assertIn(("tool_s/preprocess", "tool_s/evaluate", "EVENT"), g.edge_set())
        self.assertIn(("tool_s/evaluate", "tool_s/forces", "EVENT"), g.edge_set())
        # external buffers never renamed, module-owned created for stage outputs
        self.assertEqual(g.buffers["positions"].owner, "openmm")

    def test_combine_namespaces_module_buffers_and_merges(self):
        m = load_manifest(EXAMPLE)
        g = from_manifest(m)
        merged = combine([g], force_merge=True)
        self.assertIn("tool_s/forces_s", merged.buffers)
        self.assertNotIn("forces_s", merged.buffers)
        self.assertIn("runtime/force_merge", merged.tasks)
        self.assertIn("runtime/forces_total", merged.buffers)
        fm = merged.tasks["runtime/force_merge"]
        self.assertEqual(fm.inputs, ["tool_s/forces_s"])
        # shared external buffers survive exactly once
        self.assertIn("positions", merged.buffers)

    def test_combine_two_modules_share_externals(self):
        m = load_manifest(EXAMPLE)
        m2 = dict(m)
        m2["name"] = "tool_s2"
        merged = combine([from_manifest(m), from_manifest(m2)])
        self.assertEqual([t for t in merged.tasks if "force_merge" in t],
                         ["runtime/force_merge"])
        self.assertIn("tool_s2/forces_s", merged.buffers)


if __name__ == "__main__":
    unittest.main()
