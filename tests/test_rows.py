"""molink.rows:整段运行只打开一次的输出文件;`molink run` 存恢复点之前行已落盘。"""
import json
import os

import pytest

from molink.rows import Rows


def test_rows_are_readable_at_once_and_continue_after_close(tmp_path):
    p = tmp_path / "a.csv"; p.write_text("step\n"); r = Rows(str(p))
    r.sync(); r.close()   # 还没写过:什么都不做
    r.write("1\n"); assert p.read_text() == "step\n1\n"
    r.write("2\n"); r.sync(); r.close(); r.write("3\n"); r.close()
    assert p.read_text() == "step\n1\n2\n3\n"


def test_run_opens_each_output_once_and_syncs_before_the_state(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    from molink import compose, rows
    from molink.cli import main
    opened, order = [], []

    class Watched(Rows):
        def write(self, text):
            opened.extend([os.path.basename(self.path)] if self._fh is None else [])
            super().write(text)

        def sync(self):
            order.append("sync"); super().sync()
    monkeypatch.setattr(rows, "Rows", Watched)
    replace = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("state") if str(b).endswith("state.json") else None, replace(a, b))[1])
    spec = {"molink_compose": 1, "schedule": {"report": 5, "save": 20}, "components": [{"id": "h", "manifest": "demo_harmonic", "instance": {}}]}
    (tmp_path / "s.json").write_text(json.dumps(spec))
    out = tmp_path / "out"
    assert main(["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", str(tmp_path / "s.json"),
                 "--driver", "test_rows:driver", "--total-steps", "40", "--out", str(out)]) == 0
    assert sorted(opened) == ["energies.csv", "events.csv"]
    assert [k for i, k in enumerate(order) if i == 0 or order[i - 1] != k] == ["sync", "state"] * 2
    assert [r.split(",")[0] for r in (out / "energies.csv").read_text().splitlines()[1:]] == [str(k) for k in range(5, 41, 5)]
    assert (out / "events.csv").read_text().splitlines()[-1].startswith("40,save")


def driver(manifest, instance):
    import openmm as mm
    s = mm.System(); [s.addParticle(12.0) for _ in range(4)]
    return {"system": s, "positions": [[0.1 * i, 0, 0] for i in range(4)], "integrator": mm.VerletIntegrator(0.001), "platform": "Reference",
            "temperature": 300.0, "seed": 1}
