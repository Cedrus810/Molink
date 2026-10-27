import os
import unittest

from molink.ir import Buffer, Graph, Task, Variant, combine, from_manifest
from molink.legality import check
from molink.manifest import load_manifest
from molink.scheduler import ExecutionPlan, make_plan, replay, select_variants, validate_plan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "sdk", "examples", "tool_s", "manifest.yaml")


def legalized_example(costs=None):
    m = load_manifest(EXAMPLE)
    g = from_manifest(m)
    g = combine([g])
    rep = check(g, {"tool_s": m})
    assert rep.ok, rep.summary()
    variants = select_variants(rep.graph, costs)
    return rep.graph, variants


class TestScheduler(unittest.TestCase):
    def test_plan_respects_all_edges(self):
        g, variants = legalized_example()
        plan = make_plan(g, variants=variants)
        self.assertEqual(validate_plan(plan, g), [])

    def test_all_cuda_single_stream_without_profile(self):
        g, variants = legalized_example()
        plan = make_plan(g, variants=variants)
        self.assertEqual(set(plan.streams), {0})
        self.assertEqual(len(plan.streams[0]), len(g.tasks))
        self.assertEqual(plan.events, [])

    def test_cpu_variant_goes_to_transfer_stream_with_events(self):
        costs = {"tool_s/preprocess": {"cpu_vectorized": 0.001, "native_cuda": 0.010}}
        g, variants = legalized_example(costs)
        self.assertEqual(variants["tool_s/preprocess"], "cpu_vectorized")
        plan = make_plan(g, variants=variants, n_streams=2)
        self.assertEqual(set(plan.streams), {0, 1})
        self.assertIn("tool_s/preprocess", plan.streams[1])
        # cross-stream edge preprocess -> evaluate needs an event
        cross = [e for e in plan.events if e["after"] == "tool_s/preprocess"
                 and e["before"] == "tool_s/evaluate"]
        self.assertEqual(len(cross), 1)
        self.assertEqual(validate_plan(plan, g), [])

    def test_profile_takes_priority_over_cost_hint(self):
        g = Graph()
        g.add_buffer(Buffer(name="x", owner="module"))
        g.add_task(Task(id="t", outputs=["x"], variants=[
            Variant(id="fast", device="cuda", cost_hint=0.1),
            Variant(id="slow", device="cuda", cost_hint=9.0),
        ]))
        picked = select_variants(g, {"t": {"fast": 5.0, "slow": 0.01}})
        self.assertEqual(picked["t"], "slow")

    def test_validate_plan_catches_missing_event(self):
        g, variants = legalized_example()
        plan = make_plan(g, variants=variants, n_streams=2)
        # force a cross-stream layout without events
        plan.streams = {0: list(plan.streams[0]), 1: []}
        broken = ExecutionPlan(
            streams={"0": plan.streams[0], "1": ["runtime/force_merge"]},
            events=[], variants=plan.variants)
        g2 = g.copy()
        issues = validate_plan(broken, g2)
        self.assertTrue(issues)

    def test_validate_plan_rejects_stream_fifo_deadlock(self):
        # F6 repro: every individual edge is satisfied, but composing stream
        # FIFO order with the event waits yields b -> x -> y -> a -> b.
        g = Graph()
        for tid in ("a", "b", "x", "y"):
            g.add_task(Task(tid))
        g.add_edge("a", "b", "EVENT")
        g.add_edge("x", "y", "EVENT")
        plan = ExecutionPlan(
            streams={0: ["b", "x"], 1: ["y", "a"]},
            events=[{"id": "e1", "after": "a", "before": "b"},
                    {"id": "e2", "after": "x", "before": "y"}])
        issues = validate_plan(plan, g)
        self.assertTrue(any("cycle" in i for i in issues), issues)
        with self.assertRaises(Exception):
            replay(plan)  # the oracle: replay deadlocks on this plan

    def test_accepted_plans_always_replay(self):
        # property behind F6: whatever validate_plan accepts must replay.
        for costs in (None, {"tool_s/preprocess": {"cpu_vectorized": 0.001,
                                                   "native_cuda": 0.010}}):
            g, variants = legalized_example(costs)
            plan = make_plan(g, variants=variants, n_streams=2)
            self.assertEqual(validate_plan(plan, g), [])
            replay(plan)  # must not raise

    def test_replay_is_deterministic_and_complete(self):
        costs = {"tool_s/preprocess": {"cpu_vectorized": 0.001, "native_cuda": 0.010}}
        g, variants = legalized_example(costs)
        plan = make_plan(g, variants=variants, n_streams=2)
        ops1 = replay(plan)
        ops2 = replay(plan)
        self.assertEqual(ops1, ops2)
        launched = [op[1] for op in ops1 if op[0] == "launch"]
        self.assertEqual(sorted(launched), sorted(g.tasks))
        # every launch of a consumer must come after its producer's launch
        order = {tid: i for i, (_, tid) in enumerate((op[0], op[1]) for op in ops1 if op[0] == "launch")}
        for e in g.edges:
            self.assertLess(order[e.src], order[e.dst])

    def test_plan_json_round_trip(self):
        g, variants = legalized_example()
        plan = make_plan(g, variants=variants, n_streams=2)
        restored = ExecutionPlan.from_json(plan.to_json())
        self.assertEqual(restored.to_json(), plan.to_json())
        self.assertEqual(validate_plan(restored, g), [])

    def test_side_effect_tasks_are_serialized_in_plan(self):
        # two independent modules whose tasks have side effects must end up
        # ordered (legality M6), and the plan must respect that order.
        from molink.ir import Edge
        g = Graph()
        g.add_buffer(Buffer(name="p", owner="openmm"))
        g.add_buffer(Buffer(name="f1", owner="module"))
        g.add_buffer(Buffer(name="f2", owner="module"))
        g.add_task(Task(id="opaque_a", inputs=["p"], outputs=["f1"],
                        module="a", opaque=True))
        g.add_task(Task(id="opaque_b", inputs=["p"], outputs=["f2"],
                        module="b", opaque=True))
        rep = check(g, {})
        plan = make_plan(rep.graph, variants={})
        order = [t for ts in plan.streams.values() for t in ts]
        self.assertIn(("opaque_a", "opaque_b", "EVENT"),
                      {(e.src, e.dst, e.type) for e in rep.graph.edges})
        self.assertLess(order.index("opaque_a"), order.index("opaque_b"))


if __name__ == "__main__":
    unittest.main()
