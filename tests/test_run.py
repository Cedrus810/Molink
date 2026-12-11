"""统一入口 `molink run`(批次 D)。口径:

  * 坏 manifest / 缺 driver / 缺 --total-steps → 退出码 2,诊断在 stderr;
  * periodic_update(in_process,synthetic driver):短跑退出 0;分两段跑(200 + 400,同一 outdir 第二次自动
    续跑)与一次跑 400 的 colvar.dat / bias_versions.jsonl 逐字一致(恢复语义来自 runner 本身);
  * periodic_update(sidecar):worker 子进程 + 联合 checkpoint,退出 0;
  * observer:fake 入口挂到 driver 提供的 Simulation 上,逐帧落盘 csv。
"""

import json
import os
import shutil
import tempfile
import unittest

from molink.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE_OBSERVER = os.path.join(ROOT, "molink", "observer", "manifests", "fake_observer.yaml")
DEMO_INPROC = os.path.join(ROOT, "molink", "runtime", "manifests", "demo_periodic_inproc.yaml")
DEMO_SIDECAR = os.path.join(ROOT, "molink", "runtime", "manifests", "demo_periodic_sidecar.yaml")
BASE = os.path.join(tempfile.gettempdir(), "molink_cli_tests")


def _out(name) -> str:
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    return d


def _write_manifest(m: dict, path: str) -> str:
    import yaml
    with open(path, "w") as fh:
        yaml.safe_dump(m, fh, sort_keys=False)
    return path


class TestRunValidation(unittest.TestCase):
    def test_bad_manifest_exit_2(self):
        d = _out("bad")
        p = _write_manifest({"abi_version": "0.2", "name": "x", "version": "0.1.0", "kind": "periodic_update"},
                            os.path.join(d, "m.yaml"))
        rc = main(["run", "--manifest", p, "--total-steps", "10", "--driver", "molink.runtime.demo:build_periodic_bundle"])
        self.assertEqual(rc, 2)

    def test_missing_driver_exit_2(self):
        d = _out("nodrv")
        rc = main(["run", "--manifest", DEMO_INPROC, "--total-steps", "50", "--out", d])
        self.assertEqual(rc, 2)

    def test_missing_total_steps_exit_2(self):
        d = _out("nosteps")
        rc = main(["run", "--manifest", DEMO_INPROC, "--driver", "molink.runtime.demo:build_periodic_bundle",
                   "--out", d])
        self.assertEqual(rc, 2)

    def test_missing_instance_exit_2(self):
        rc = main(["run", "--manifest", FAKE_OBSERVER, "--total-steps", "1000",
                   "--driver", "molink.runtime.demo:build_observer_simulation"])
        self.assertEqual(rc, 2)

    def test_bad_driver_spec_exit_2(self):
        d = _out("badspec")
        rc = main(["run", "--manifest", DEMO_INPROC, "--total-steps", "50", "--driver", "not-a-spec", "--out", d])
        self.assertEqual(rc, 2)

    def test_force_provider_validates_but_not_executable(self):
        # v0.2 force_provider(契约 §4.4 形态)过校验器,但 `molink run` 还不能执行它
        d = _out("fp")
        m = {"abi_version": "0.2", "name": "jax_mlp", "version": "0.0.0", "kind": "force_provider",
             "timing": {"policy": "same_step"},
             "physics": {"result": ["energy", "forces"], "force_semantics": "conservative_gradient",
                         "energy_units": "kJ/mol", "force_units": "kJ/mol/nm", "position_units": "nm"},
             "process": {"model": "in_process"},
             "resources": {"gpu": {"critical_path": True, "memory": {"framework_prealloc": False}}},
             "adapter": {"type": "python_callable", "framework": "jax"}}
        p = _write_manifest(m, os.path.join(d, "m.yaml"))
        rc = main(["run", "--manifest", p, "--total-steps", "10", "--driver", "molink.runtime.demo:build_periodic_bundle"])
        self.assertEqual(rc, 2)


class TestRunPeriodic(unittest.TestCase):
    def test_inproc_split_resume_is_byte_identical_to_one_run(self):
        da, db = _out("inproc_A"), _out("inproc_B")
        argv = ["run", "--manifest", DEMO_INPROC, "--driver", "molink.runtime.demo:build_periodic_bundle"]
        self.assertEqual(main(argv + ["--total-steps", "400", "--out", da]), 0)
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", db]), 0)
        # the second call resumes from db/state.json (200) and continues on the same grid
        self.assertEqual(main(argv + ["--total-steps", "400", "--out", db, "--resume"]), 0)
        for f in ("colvar.dat", "bias_versions.jsonl"):
            a = open(os.path.join(da, f)).read()
            b = open(os.path.join(db, f)).read()
            self.assertEqual(a, b, f)
        sa = json.load(open(os.path.join(da, "state.json")))
        sb = json.load(open(os.path.join(db, "state.json")))
        self.assertEqual(sa["step"], 400)
        self.assertEqual(sb["step"], 400)
        self.assertEqual(sa["version"], sb["version"])
        del sa["written"], sb["written"]  # timestamps differ by design
        self.assertEqual(sa, sb)

    def test_sidecar_run(self):
        d = _out("sidecar_run")
        rc = main(["run", "--manifest", DEMO_SIDECAR, "--driver", "molink.runtime.demo:build_periodic_bundle",
                   "--total-steps", "200", "--out", d])
        self.assertEqual(rc, 0)
        st = json.load(open(os.path.join(d, "state.json")))
        self.assertEqual(st["step"], 200)
        self.assertIn("sidecar", st)  # joint checkpoint carries the sidecar state (protocol esc.v2, D3)
        self.assertTrue(os.path.exists(os.path.join(d, "sidecar", "config.yaml")))

    def test_sidecar_async_lagged_run(self):
        # manifest mode async_lagged maps to the runner's "async" (review 2026-11-18: it used to be checked against
        # MethodSpec.modes under the manifest name and was always refused)
        import yaml
        d = _out("sidecar_async")
        m = yaml.safe_load(open(DEMO_SIDECAR))
        m["timing"]["mode"] = "async_lagged"
        p = _write_manifest(m, os.path.join(d, "m.yaml"))
        rc = main(["run", "--manifest", p, "--driver", "molink.runtime.demo:build_periodic_bundle",
                   "--total-steps", "200", "--out", os.path.join(d, "out")])
        self.assertEqual(rc, 0)
        st = json.load(open(os.path.join(d, "out", "state.json")))
        self.assertEqual(st["step"], 200)
        ident = json.load(open(os.path.join(d, "out", "identity.json")))
        self.assertEqual(ident["run"]["mode"], "async")


class TestRunObserver(unittest.TestCase):
    def test_fake_observer_end_to_end(self):
        d = _out("observer")
        instance = {"outputs": {"records": {"path": os.path.join(d, "records.csv")}},
                    "module": {"config": {"started": os.path.join(d, "started"), "ref_extent": 14.0}}}
        ip = os.path.join(d, "instance.json")
        with open(ip, "w") as fh:
            json.dump(instance, fh)
        rc = main(["run", "--manifest", FAKE_OBSERVER, "--instance", ip, "--total-steps", "1000",
                   "--driver", "molink.runtime.demo:build_observer_simulation"])
        self.assertEqual(rc, 0)
        rows = open(os.path.join(d, "records.csv")).read().strip().splitlines()
        # fake_observer.yaml: interval_steps 500 -> two records at 500 and 1000 (+ header row)
        self.assertEqual(len(rows), 3, rows)
        self.assertIn("delta_g_mmpbsa", rows[0])
        meta = json.load(open(os.path.join(d, "records.csv.meta.json")))
        self.assertEqual(meta["timing"]["policy"], "lagged")
        self.assertEqual(meta["final"]["n_reports"], 2)


DEMO_FP = os.path.join(ROOT, "molink", "forces", "manifests", "demo_harmonic.yaml")
DPA4_FP = os.path.join(ROOT, "molink", "forces", "manifests", "dpa4_deepmd.yaml")
FP_DRIVER = "molink.runtime.demo:build_force_provider_md"


def _instance(d, inst) -> str:
    p = os.path.join(d, "instance.json")
    with open(p, "w") as fh:
        json.dump(inst, fh)
    return p


class TestRunForceProvider(unittest.TestCase):
    """force_provider + adapter openmm_force（用户 2026-11-19："下一步就补 molink run 的 force_provider + openmm_force 执行入口"）。"""

    def test_demo_run_writes_energies_and_run_json(self):
        d = _out("fp_demo")
        ip = _instance(d, {"k": 200.0, "force_group": 3})
        rc = main(["run", "--manifest", DEMO_FP, "--instance", ip, "--total-steps", "200", "--driver", FP_DRIVER,
                   "--out", os.path.join(d, "out")])
        self.assertEqual(rc, 0)
        rows = open(os.path.join(d, "out", "energies.csv")).read().strip().splitlines()
        self.assertEqual(rows[0].split(","), ["step", "time_ps", "potential_kJmol", "kinetic_kJmol", "total_kJmol",
                                              "module_kJmol"])
        self.assertEqual([int(r.split(",")[0]) for r in rows[1:]], [50, 100, 150, 200])  # report_interval 50
        self.assertTrue(all(float(r.split(",")[5]) > 0.0 for r in rows[1:]))  # module group energy recorded
        meta = json.load(open(os.path.join(d, "out", "run.json")))
        self.assertEqual(meta["manifest"], "demo_harmonic")
        self.assertEqual(meta["force_indices"], [1])  # driver's bonds are force 0
        self.assertEqual(meta["force_group"], 3)
        self.assertEqual((meta["started_at_step"], meta["finished_at_step"]), (0, 200))
        self.assertEqual(json.load(open(os.path.join(d, "out", "state.json")))["step"], 200)

    def test_split_resume_matches_one_run(self):
        da, db = _out("fp_A"), _out("fp_B")
        ip = _instance(da, {"k": 200.0, "force_group": 3})
        argv = ["run", "--manifest", DEMO_FP, "--instance", ip, "--driver", FP_DRIVER]
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", os.path.join(da, "out")]), 0)
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", os.path.join(db, "out")]), 0)
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", os.path.join(db, "out"), "--resume"]), 0)
        a = open(os.path.join(da, "out", "energies.csv")).read()
        b = open(os.path.join(db, "out", "energies.csv")).read()
        self.assertEqual(a, b)  # Reference platform + OpenMM checkpoint: bitwise continuation
        self.assertEqual(json.load(open(os.path.join(db, "out", "run.json")))["started_at_step"], 100)

    def test_interrupt_between_checkpoint_and_state_resumes_right(self):
        """2026-12-07(docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §1):第 100 步的 checkpoint 写好后、发布 state.json
        的 os.replace 失败一次。state.json 仍指第 50 步及其 checkpoint;再跑 --total-steps 100 从 50 续,energies.csv
        与连续作业逐字相同。修复前:checkpoint.chk 已被第 100 步覆盖,续跑按 50 计步,最后一行标 100、时间 0.300000。"""
        from unittest import mock
        import molink.cli as cli
        da, db = _out("fp_int_A"), _out("fp_int_B")
        ip = _instance(da, {"k": 200.0, "force_group": 3})
        argv = ["run", "--manifest", DEMO_FP, "--instance", ip, "--driver", FP_DRIVER]
        oa, ob = os.path.join(da, "out"), os.path.join(db, "out")
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", oa]), 0)
        self.assertEqual(main(argv + ["--total-steps", "50", "--out", ob]), 0)
        real = os.replace

        def flaky(src, dst):
            if os.path.basename(dst) == "state.json":
                raise OSError("injected: state.json not published")
            return real(src, dst)
        with mock.patch.object(cli.os, "replace", side_effect=flaky):
            self.assertEqual(main(argv + ["--total-steps", "100", "--out", ob]), 1)
        st = json.load(open(os.path.join(ob, "state.json")))
        self.assertEqual((st["step"], st["checkpoint"]), (50, "checkpoint_50.chk"))
        self.assertTrue(os.path.isfile(os.path.join(ob, "checkpoint_50.chk")))
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", ob, "--resume"]), 0)
        a = open(os.path.join(oa, "energies.csv")).read()
        b = open(os.path.join(ob, "energies.csv")).read()
        self.assertEqual(a, b)
        self.assertEqual(b.strip().splitlines()[-1].split(",")[:2], ["100", "0.200000"])
        self.assertEqual(sorted(f for f in os.listdir(ob) if f.endswith(".chk")), ["checkpoint_100.chk"])

    def test_legacy_single_checkpoint(self):
        """2026-12-07 前写的输出(checkpoint.chk、state.json 不指名):步数一致照常续;不一致时报错退出 1,不动 csv。"""
        da, db = _out("fp_leg_A"), _out("fp_leg_B")
        ip = _instance(da, {"k": 200.0, "force_group": 3})
        argv = ["run", "--manifest", DEMO_FP, "--instance", ip, "--driver", FP_DRIVER]
        oa, ob = os.path.join(da, "out"), os.path.join(db, "out")
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", oa]), 0)
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", ob]), 0)
        os.rename(os.path.join(ob, "checkpoint_100.chk"), os.path.join(ob, "checkpoint.chk"))
        sp = os.path.join(ob, "state.json")
        json.dump({"step": 100, "written": "legacy"}, open(sp, "w"))
        bad = os.path.join(db, "bad")
        shutil.copytree(ob, bad)
        json.dump({"step": 50, "written": "legacy"}, open(os.path.join(bad, "state.json"), "w"))
        csv_before = open(os.path.join(bad, "energies.csv")).read()
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", bad]), 1)
        self.assertEqual(open(os.path.join(bad, "energies.csv")).read(), csv_before)
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", ob]), 0)
        self.assertEqual(open(os.path.join(oa, "energies.csv")).read(), open(os.path.join(ob, "energies.csv")).read())
        self.assertEqual(sorted(f for f in os.listdir(ob) if f.endswith(".chk")), ["checkpoint_200.chk"])

    def test_bad_instance_exit_2(self):
        d = _out("fp_badinst")
        ip = _instance(d, {"periodic": False})  # dpa4_deepmd needs 'model' -> builder ValueError before any import
        rc = main(["run", "--manifest", DPA4_FP, "--instance", ip, "--total-steps", "10", "--driver", FP_DRIVER,
                   "--out", os.path.join(d, "out")])
        self.assertEqual(rc, 2)

    def test_missing_driver_exit_2(self):
        d = _out("fp_nodrv")
        rc = main(["run", "--manifest", DEMO_FP, "--total-steps", "10", "--out", os.path.join(d, "out")])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
