# `molink run` 执行 force_provider + openmm_force：DPA4 端到端（2026-11-19，181，2080 Ti）

用户原话（2026-11-19）："下一步就补 molink run 的 force_provider + openmm_force 执行入口。 这能把已经验证的 Python 接入收成可直接使用的作业入口"

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `molink/cli.py` `_run_force_provider` 的文档串 | 执行入口做什么、输出、续跑语义 |
| `water306_driver.py`、`instance_sm75.json` | 真实作业的 driver 与实例配置怎么写 |

## 0. 做了什么

| 文件 | 内容 |
|---|---|
| `molink/cli.py` | `_run_force_provider`：只接 `adapter.type: openmm_force`（native_c_abi 照旧走 build/plan，python_callable 不支持，均退出码 2）。`--driver` 返回 MD 侧 dict（`system` 不含模块的力、`positions` nm、`integrator`、`platform` 名，可选 `properties`、`box`、`temperature`+`seed`、`report_interval`）；`molink.forces.attach` 把模块 Force 加进 System → 建 Context → 每 `report_interval` 步写一行 `energies.csv`（总势能、动能、总能、模块组能量）并存 OpenMM checkpoint + `state.json`；结束写 `run.json`（平台、属性、粒子数、积分器、步长、ms/步）。同一 `--out` 再跑从最后的 checkpoint 续，并丢掉 checkpoint 之后的 csv 行。实例 / builder 错 → 2，driver / Context / 运行错 → 1。没加新的检查门 |
| `molink/runtime/demo.py` | 新 driver `build_force_provider_md`（8 粒子链，Reference） |
| `molink/forces/entries/demo_harmonic.py`、`molink/forces/manifests/demo_harmonic.yaml` | 演示 / 测试用 builder 与 manifest（不是物理模块） |
| `tests/test_run.py` | 新增 4 个：演示路径输出；分两段续跑与一次跑完 `energies.csv` 逐字相同（Reference）；坏实例 → 2；缺 driver → 2 |

测试：`openmm_dev/bin/python -m pytest tests/test_run.py tests/test_forces_openmm_force.py tests/test_cli.py` → 31 passed（2026-11-19，181）。

## 1. DPA4 真作业（`run.sh`；`openmm_dpa4c` 只运行；`.pt2` 2 档 sm_75；181 GPU 跑前 0 %、无计算进程）

命令（`run.sh` 里）：
```bash
PYTHONPATH=/home/ruigengji/molink:<本目录>:/home/ruigengji/OpenMMML-DPA4C/build/python \
  openmm_dpa4c/bin/python -m molink.cli run --manifest molink/forces/manifests/dpa4_deepmd.yaml \
  --instance instance_sm75.json --driver water306_driver:build --total-steps 400 --out out_once
```

| | 结果 |
|---|---|
| 一次 400 步（`once.log`、`out_once/`） | 退出 0；4 行能量；`run.json`：force 下标 [0]、group 1、CUDA mixed、306 粒子、16.5 ms/步 |
| 200 + 续到 400（`split1.log`、`split2.log`、`out_split/`） | 两次都退出 0；第二次"resuming … at step 200"，`started_at_step` 200 |
| 一次 vs 分段，400 步总能量 | −20470082.7499 / −20470082.7495 kJ/mol |
| 一次 vs 分段，100 步（续跑之前）总能量 | −20470084.9085 / −20470084.9075：差约 1e-3，是 DeepmdForce 自身的不确定性（重复计算噪声 \|dE\| 约 1e-3，`experiments/2026-11-19_dpa4_molink_coexist/RESULTS.md`），不是续跑带来的 |
| 400 步内总能量 | −20470084.91 → −20470082.75（0.2 ps，Verlet 0.5 fs） |

- 16.5–19.1 ms/步比直接调用时的 13.2 ms/步多，包含每 100 步一次能量查询（两次 `getState`）和往 NFS 写 checkpoint；没拆。
- 每次运行打印 7 行 `NOTE opaque: side_effects.* undeclared`（manifest 没写 side_effects，按契约降为 opaque），只是提示。

## 2. 没做

- 没在 fulda 上跑这个入口（要用 fulda 冻结的 sm_120 `.pt2`，实例里换 `model` 即可）。
- 长轨迹、NVT、能量守恒的 dt 对照没做（这是入口的冒烟，不是物理验证）。
