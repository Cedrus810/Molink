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


def _snapshot(d):
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}


class _FakeMethod:
    """进程内方法(molink.runtime.local_methods 的接口):每个边界计数一次,状态 = 计数与最后边界的步号。"""

    def __init__(self, name="fake", width=1):
        self.name, self.width, self.n, self.steps = name, width, 0, []

    def validate(self, state):
        import numpy as np
        if set(state) != {"n", "last"} or np.asarray(state["n"]).shape != (self.width,):
            raise ValueError(f"bad state {sorted(state)}")

    def start(self, context, outdir, step, state, report):
        import numpy as np
        self.n = 0 if state is None else int(np.asarray(state["n"])[0])

    def boundary(self, context, step):
        self.n += 1
        self.steps.append(step)

    def state(self):
        import numpy as np
        return {"n": np.full(self.width, self.n), "last": np.asarray(self.steps[-1] if self.steps else 0)}


class TestForceProviderResumeGuard(unittest.TestCase):
    """2026-12-16 底座 TODO P0.1(docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md):state.json 存在即续跑;续跑输入
    (state.json、它指的 checkpoint、步号、进程内方法状态)全部校验通过之前不改输出目录。故障注入后退出 1,目录逐字节不变;
    修复前 checkpoint 缺失时落到从头跑的分支,energies.csv 被重写成只剩表头。"""

    def _argv(self, d):
        ip = _instance(d, {"k": 200.0, "force_group": 3})
        return ["run", "--manifest", DEMO_FP, "--instance", ip, "--driver", FP_DRIVER]

    def _refused(self, argv, out, methods=None):
        from unittest import mock
        before = _snapshot(out)
        if methods is None:
            rc = main(argv + ["--total-steps", "200", "--out", out])
        else:
            with mock.patch("molink.runtime.local_methods.take", return_value=methods):
                rc = main(argv + ["--total-steps", "200", "--out", out])
        self.assertEqual(rc, 1)
        self.assertEqual(_snapshot(out), before)

    def test_missing_checkpoint_keeps_outputs_then_resumes_after_restore(self):
        da, db = _out("fpg_miss_A"), _out("fpg_miss_B")
        argv = self._argv(da)
        oa, ob = os.path.join(da, "out"), os.path.join(db, "out")
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", oa]), 0)
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", ob]), 0)
        chk = os.path.join(ob, "checkpoint_100.chk")
        keep = os.path.join(db, "kept.chk")
        os.rename(chk, keep)
        self._refused(argv, ob)
        os.rename(keep, chk)
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", ob]), 0)
        self.assertEqual(open(os.path.join(oa, "energies.csv")).read(), open(os.path.join(ob, "energies.csv")).read())

    def test_step_mismatch_corrupt_checkpoint_corrupt_state(self):
        d = _out("fpg_bad")
        argv = self._argv(d)
        base = os.path.join(d, "base")
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", base]), 0)
        cases = {}
        for name in ("step", "chk", "state", "nostep"):
            cases[name] = os.path.join(d, name)
            shutil.copytree(base, cases[name])
        sp = lambda k: os.path.join(cases[k], "state.json")  # noqa: E731
        st = json.load(open(sp("step")))
        st["step"] = 50                                                      # 名字指第 100 步的 checkpoint
        json.dump(st, open(sp("step"), "w"))
        c = os.path.join(cases["chk"], "checkpoint_100.chk")
        raw = open(c, "rb").read()
        open(c, "wb").write(raw[:len(raw) // 2])                             # 截断
        open(sp("state"), "w").write('{"step": 100, "checkp')               # 写到一半
        json.dump({"checkpoint": "checkpoint_100.chk"}, open(sp("nostep"), "w"))
        # 截断的 checkpoint 在 Reference 平台上能加载、步号也对(实测):靠 state.json 记的大小 / sha256 拦下
        cases["swap"] = os.path.join(d, "swap")                              # 同名文件换成另一次运行同一步的
        shutil.copytree(base, cases["swap"])
        other = os.path.join(d, "other")
        a2 = argv[:]
        a2[a2.index("--instance") + 1] = _instance(d, {"k": 150.0, "force_group": 3})
        self.assertEqual(main(a2 + ["--total-steps", "100", "--out", other]), 0)
        shutil.copy(os.path.join(other, "checkpoint_100.chk"), os.path.join(cases["swap"], "checkpoint_100.chk"))
        for name, out in cases.items():
            with self.subTest(name):
                self._refused(argv, out)

    def test_method_state_missing_or_mismatched(self):
        d = _out("fpg_local")
        argv = self._argv(d)
        base, plain = os.path.join(d, "base"), os.path.join(d, "plain")
        from unittest import mock
        with mock.patch("molink.runtime.local_methods.take", return_value=[_FakeMethod()]):
            self.assertEqual(main(argv + ["--total-steps", "100", "--out", base]), 0)
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", plain]), 0)
        st = json.load(open(os.path.join(base, "state.json")))
        self.assertEqual(st["local"], "local_100.npz")
        cases = {n: os.path.join(d, n) for n in ("npz_missing", "shape", "renamed", "dropped")}
        for out in cases.values():
            shutil.copytree(base, out)
        os.remove(os.path.join(cases["npz_missing"], "local_100.npz"))
        cases["npz_trunc"] = os.path.join(d, "npz_trunc")
        shutil.copytree(base, cases["npz_trunc"])
        lp = os.path.join(cases["npz_trunc"], "local_100.npz")
        open(lp, "wb").write(open(lp, "rb").read()[:-10])
        with self.subTest("npz truncated"):
            self._refused(argv, cases["npz_trunc"], [_FakeMethod()])
        with self.subTest("npz_missing"):
            self._refused(argv, cases["npz_missing"], [_FakeMethod()])
        with self.subTest("shape (validate)"):
            self._refused(argv, cases["shape"], [_FakeMethod(width=3)])
        with self.subTest("other method name"):
            self._refused(argv, cases["renamed"], [_FakeMethod(name="other")])
        with self.subTest("module now without methods"):
            self._refused(argv, cases["dropped"])
        with self.subTest("run written without methods"):
            self._refused(argv, plain, [_FakeMethod()])

    def test_identity_change_refused_legacy_without_identity_resumes(self):
        """P0.2:新开的运行写 identity.json(manifest、实例、力下标、进程内方法);续跑时实例变了 → 退出 1、目录不变。
        2026-12-16 前写的输出(无 identity.json、state.json 无 files)按已有字段照常续跑。"""
        da, db = _out("fpg_id_A"), _out("fpg_id_B")
        argv = self._argv(da)
        oa, ob = os.path.join(da, "out"), os.path.join(db, "out")
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", oa]), 0)
        self.assertEqual(main(argv + ["--total-steps", "100", "--out", ob]), 0)
        ident = json.load(open(os.path.join(ob, "identity.json")))
        self.assertEqual((ident["manifest"]["name"], ident["instance"]["k"], ident["force_indices"]),
                         ("demo_harmonic", 200.0, [1]))
        a2 = argv[:]
        a2[a2.index("--instance") + 1] = _instance(db, {"k": 150.0, "force_group": 3})
        self._refused(a2, ob)
        legacy = os.path.join(db, "legacy")
        shutil.copytree(ob, legacy)
        os.remove(os.path.join(legacy, "identity.json"))
        sp = os.path.join(legacy, "state.json")
        st = json.load(open(sp))
        st.pop("files")
        json.dump(st, open(sp, "w"))
        self.assertEqual(main(argv + ["--total-steps", "200", "--out", legacy]), 0)
        self.assertEqual(open(os.path.join(oa, "energies.csv")).read(),
                         open(os.path.join(legacy, "energies.csv")).read())

    def test_method_state_resumes(self):
        """正常路径:方法状态随 checkpoint 存取,分两段跑与一口气跑的边界序列和最终状态一致。"""
        from unittest import mock
        import numpy as np
        d = _out("fpg_local_ok")
        argv = self._argv(d)
        oa, ob = os.path.join(d, "a"), os.path.join(d, "b")
        ma = _FakeMethod()
        with mock.patch("molink.runtime.local_methods.take", return_value=[ma]):
            self.assertEqual(main(argv + ["--total-steps", "200", "--out", oa]), 0)
        m1, m2 = _FakeMethod(), _FakeMethod()
        with mock.patch("molink.runtime.local_methods.take", return_value=[m1]):
            self.assertEqual(main(argv + ["--total-steps", "100", "--out", ob]), 0)
        with mock.patch("molink.runtime.local_methods.take", return_value=[m2]):
            self.assertEqual(main(argv + ["--total-steps", "200", "--out", ob]), 0)
        self.assertEqual(ma.steps, m1.steps + m2.steps)
        self.assertEqual((ma.n, m2.n), (4, 4))
        with np.load(os.path.join(ob, "local_200.npz")) as z:
            self.assertEqual(int(z["fake/n"][0]), 4)
        rec = json.load(open(os.path.join(ob, "state.json")))["files"]
        self.assertEqual(rec["local"]["size"], os.path.getsize(os.path.join(ob, "local_200.npz")))
        self.assertEqual(rec["checkpoint"]["size"], os.path.getsize(os.path.join(ob, "checkpoint_200.chk")))
        self.assertEqual(sorted(f for f in os.listdir(ob) if f.startswith("local_")), ["local_200.npz"])
        self.assertEqual(open(os.path.join(oa, "energies.csv")).read(), open(os.path.join(ob, "energies.csv")).read())


class TestLoadedIdentity(unittest.TestCase):
    """2026-12-16 底座 TODO P1.4:run.json 记实际加载的平台与模块库;diff_loaded 列出变化。"""

    def test_run_json_records_loaded(self):
        d = _out("fp_loaded")
        ip = _instance(d, {"k": 200.0, "force_group": 3})
        self.assertEqual(main(["run", "--manifest", DEMO_FP, "--instance", ip, "--total-steps", "100", "--driver",
                               FP_DRIVER, "--out", os.path.join(d, "out")]), 0)
        meta = json.load(open(os.path.join(d, "out", "run.json")))
        self.assertEqual(meta["loaded"]["platform"], "Reference")
        self.assertEqual(meta["loaded"]["forces"], [])          # demo_harmonic 不是 MOLINKForce
        self.assertNotIn("loaded_diff_vs_admission", meta)

    def test_diff_loaded(self):
        from molink.forces.loaded import diff_loaded
        a = {"platform": "CUDA", "properties": {"DeviceName": "RTX 2080 Ti", "Precision": "mixed"},
             "forces": [{"index": 1, "modules": [{"library": "/x/lib.so", "size": 10,
                                                   "exports": {"molink_jax_mlp_check_overflow": False}}]}]}
        b = json.loads(json.dumps(a))
        self.assertEqual(diff_loaded(a, b), [])
        b["properties"]["DeviceName"] = "RTX 5090"
        b["forces"][0]["modules"][0].update(size=11, exports={"molink_jax_mlp_check_overflow": True})
        d = diff_loaded(a, b)
        self.assertEqual(len(d), 3)
        self.assertTrue(any("DeviceName" in x for x in d) and any("size" in x for x in d)
                        and any("exports" in x for x in d))


class TestForceProviderEventSchedule(unittest.TestCase):
    """2026-12-16 底座 TODO P0.3(docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md):driver 的 schedule 分别给 report / update /
    save 步号。周期 60 / 100 / 250 跑到 600;另一份在第 175 步停下(本次调用的终点,不在 save 表上 → 额外快照,标
    unscheduled)再续到 600。核对:update 无遗漏、无重复;同一步事件顺序固定 report → update → save;两份 energies.csv
    与 events.csv 中除额外快照那一行外逐字相同。"""

    SCHED = {"report": 60, "update": 100, "save": 250}

    def _run(self, out, total, method):
        from unittest import mock
        import molink.runtime.demo as demo
        real = demo.build_force_provider_md

        def build(m, inst):
            b = real(m, inst)
            b["schedule"] = dict(self.SCHED)
            return b
        d = os.path.dirname(out)
        argv = ["run", "--manifest", DEMO_FP, "--instance", _instance(d, {"k": 200.0, "force_group": 3}),
                "--driver", FP_DRIVER, "--total-steps", str(total), "--out", out]
        with mock.patch.object(demo, "build_force_provider_md", build), \
                mock.patch("molink.runtime.local_methods.take", return_value=[method]):
            return main(argv)

    def test_periods_and_interrupt(self):
        da, db = _out("fps_A"), _out("fps_B")
        oa, ob = os.path.join(da, "out"), os.path.join(db, "out")
        ma, m1, m2 = _FakeMethod(), _FakeMethod(), _FakeMethod()
        self.assertEqual(self._run(oa, 600, ma), 0)
        self.assertEqual(ma.steps, [100, 200, 300, 400, 500, 600])
        rows = [int(r.split(",")[0]) for r in open(os.path.join(oa, "energies.csv")).read().splitlines()[1:]]
        self.assertEqual(rows, list(range(60, 601, 60)))
        ev = [tuple(r.split(",")) for r in open(os.path.join(oa, "events.csv")).read().splitlines()[1:]]
        at = lambda k: [e[1] for e in ev if int(e[0]) == k]  # noqa: E731
        self.assertEqual(at(300), ["report", "update"])
        self.assertEqual(at(500), ["update", "save"])
        self.assertEqual(at(600), ["report", "update", "save"])                # 终点 600 不在 save 表上:额外快照
        self.assertEqual([e for e in ev if e[1] == "save"], [("250", "save", ""), ("500", "save", ""),
                                                             ("600", "save", "unscheduled(end)")])
        self.assertEqual(self._run(ob, 175, m1), 0)
        st = json.load(open(os.path.join(ob, "state.json")))
        self.assertEqual((st["step"], st.get("scheduled")), (175, False))
        self.assertEqual(self._run(ob, 600, m2), 0)
        self.assertEqual(m1.steps + m2.steps, ma.steps)                        # 无遗漏、无重复
        self.assertEqual(open(os.path.join(oa, "energies.csv")).read(), open(os.path.join(ob, "energies.csv")).read())
        eb = [tuple(r.split(",")) for r in open(os.path.join(ob, "events.csv")).read().splitlines()[1:]]
        extra = [e for e in eb if e not in ev]
        self.assertEqual(extra, [("175", "save", "unscheduled(end)")])
        self.assertEqual([e for e in eb if e != extra[0]], ev)

    def test_step_lists_and_bad_schedule(self):
        """显式步号列表;坏 schedule 退出 2。"""
        d = _out("fps_list")
        out = os.path.join(d, "out")
        m = _FakeMethod()
        self.SCHED = {"report": [30, 90], "update": [10, 90, 95], "save": [90]}
        self.assertEqual(self._run(out, 100, m), 0)
        self.assertEqual(m.steps, [10, 90, 95])
        ev = [tuple(r.split(","))[:2] for r in open(os.path.join(out, "events.csv")).read().splitlines()[1:]]
        self.assertEqual(ev, [("10", "update"), ("30", "report"), ("90", "report"), ("90", "update"), ("90", "save"),
                              ("95", "update"), ("100", "save")])
        for bad in ({"report": 0, "save": 10}, {"report": 10}, {"refresh": 5, "save": 10}, {"save": [3, -1]}):
            self.SCHED = bad
            with self.subTest(bad):
                self.assertEqual(self._run(os.path.join(d, "bad"), 20, _FakeMethod()), 2)

    def test_schedule_change_on_resume(self):
        """2026-12-16 复核发现:第 175 步停下后把 update 从 100 改成 150 仍能续跑,更新步号变成 100 → 300 → 450 → 600。
        调度现在记在 identity.json 的 protocol 里:改了就退出 1,输出目录逐字节不变;不改照常续跑。"""
        d = _out("fps_change")
        out = os.path.join(d, "out")
        self.assertEqual(self._run(out, 175, _FakeMethod()), 0)
        self.assertEqual(json.load(open(os.path.join(out, "identity.json")))["protocol"]["schedule"], self.SCHED)
        before = {f: open(os.path.join(out, f), "rb").read() for f in sorted(os.listdir(out))}
        self.SCHED = {"report": 60, "update": 150, "save": 250}
        m = _FakeMethod()
        self.assertEqual(self._run(out, 600, m), 1)
        self.assertEqual(m.steps, [])
        self.assertEqual({f: open(os.path.join(out, f), "rb").read() for f in sorted(os.listdir(out))}, before)
        self.SCHED = {"report": 60, "update": 100, "save": 250}
        m = _FakeMethod()
        self.assertEqual(self._run(out, 600, m), 0)
        self.assertEqual(m.steps, [200, 300, 400, 500, 600])

    def test_identity_without_protocol(self):
        """protocol 之前写的 identity.json(没有这一项):只提示,照常续跑。"""
        d = _out("fps_oldid")
        out = os.path.join(d, "out")
        self.assertEqual(self._run(out, 175, _FakeMethod()), 0)
        ip = os.path.join(out, "identity.json")
        old = json.load(open(ip))
        del old["protocol"]
        with open(ip, "w") as fh:
            json.dump(old, fh)
        m = _FakeMethod()
        self.assertEqual(self._run(out, 600, m), 0)
        self.assertEqual(m.steps, [200, 300, 400, 500, 600])


if __name__ == "__main__":
    unittest.main()
