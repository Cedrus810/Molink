# JAX 边容量溢出：结果提交前检查（2026-12-08）

用户 2026-12-08："继续补代码"。做的是 `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §4 的"JAX 边容量溢出"：异步回读让报错前一两步使用截断的边；长跑前要防止受影响的输出和 checkpoint 被提交为有效结果；要用小容量负对照覆盖报告边界和作业最后一步，并量化正常路径的开销。全程没跑 git，改动未提交。

## 结论

- **修复前有两种错误提交**（下表"没有检查"一列，在 kasuga01 上实际复现）：
  1. 溢出发生在报告边界那次评估时，那一行能量和 checkpoint 照样写出；下一步才报错，续跑点就是坏的。
  2. 溢出发生在作业最后一次评估时，**退出码 0**，写出最后一行和 checkpoint，错误完全不暴露。
- **修复后**两种情况都在提交之前停下：退出码 1，那一段不写行、不写 checkpoint，`state.json` 停在上一个有效的恢复点。
- 正常路径的开销测不出来：pair_mlp 在 2080 Ti 上，新库 1.127–1.128 ms/步，旧库 1.126–1.130 ms/步，各 3 个进程交替。

## 做法

- 模块（`sdk/modules/jax_mlp/jax_mlp_module.cpp`，改前备份为 `.bak_20261208`）：
  - 进程内维护一张实例表；
  - 每次把溢出标志拷回主机后记一个 event（`ev_flag`）；
  - 新导出 `molink_jax_mlp_check_overflow(msg, n)`：同步每个实例的 `ev_flag`，看标志，返回溢出的实例数；
  - 测试开关 `MOLINK_JAX_MLP_TEST_OVERFLOW_AT=K`：第 K 次 enqueue 执行后把标志置 1，只用于负对照；
  - 原来"下一次 enqueue 开头检查标志"的逻辑不变。
- `molink/runtime/commit_checks.py`（新）：提交前检查的登记表。`register(key, fn)` 登记，`run()` 依次执行，有一个抛错就不提交。
- `molink/jaxmlp/force.py`：`JaxForce` 建好后调用 `register_overflow_check(module)`，用 ctypes 打开同一路径的 `.so`。同一路径的 `.so` 在一个进程里只加载一次，所以拿到的就是插件正在用的那份。旧版 `.so` 没有这个函数时只提示一次，照旧运行，不拦。
- 调用点：
  - `SegmentRunner._run`：每段 `_boundary` 之前。`SidecarRunner` 走同一个循环，openmm-ES 的 runner 继承自它，也都覆盖到。
  - `molink run` 的 force_provider 路径：写 `energies.csv` 行和 checkpoint 之前。

## 负对照（kasuga01 2080 Ti，pair_mlp，CUDA mixed，`molink run` 100 步，报告间隔 50）

注入位置由 enqueue 计数确定：50 步共 52 次评估（初始 1 次、每步 1 次、边界上取能量 1 次），100 步共 103 次（`dry50/`、`dry100/`）。"没有检查"一列用 `run_case.py --no-check` 把检查换成空操作，代表修复前的行为。

| 情形 | 有检查 | 没有检查 |
|---|---|---|
| 第 52 次评估溢出（第 50 步的报告边界） | rc 1；不写行、不写 checkpoint | rc 1；**写了第 50 步的行和 checkpoint_50**，下一次评估才报错 |
| 第 103 次评估溢出（作业最后一步） | rc 1；行只到 50，`state.json` 停在 50（有效） | **rc 0**；写了第 50、100 步的行和 checkpoint_100 |
| 真实小容量（`--capacity 20000`，实际要 46665 对） | rc 1；不写行、不写 checkpoint | 同左（第一次评估就溢出，下一次评估就报错） |

日志：`inj_boundary50_*`、`inj_last100_*`、`cap20000_*`（目录与 `.log`）。第一轮注入因为 zsh 不拆分 `set -- $spec`，两个场景共用了输出目录、发生了误续跑，结果作废；表中是用 bash 重跑的结果。

## 测试

- `tests/runtime/test_commit_checks.py`（新）3 passed：登记表；`SegmentRunner` 在第 3 个边界抛错时 colvar 只到 100、`state.json` 停在 100，续跑后补齐；CLI 在第 2 个报告点抛错时 csv 只到 50。
- 整套 `tests tests/observer tests/runtime`（`JAX_PLATFORMS=cpu`，openmm_dev）：265 passed（`pytest_molink.log`）。

## 计时（`timing/`）

`../2026-12-07_mace_pair_radial/timing_n.py`，pair_mlp，9 轮 × 100 步，旧库（`2026-12-03_cueq_probe/b2_5/build`）与新库（`build/`）各 3 个进程交替：旧库 1.126 / 1.130 / 1.130 ms/步，新库 1.127 / 1.127 / 1.128 ms/步。提交点上的同步发生在 `getState` 之后，GPU 已经空了，没有单独计时。

## 没做 / 注意

- 新库只编在 `build/`（kasuga01，conda g++）。现有作业引用的旧库（`b2_5/build`、fulda 的 `2026-12-04_mace_fulda/build` 等）没有替换；用旧库时只打印 NOTE，行为不变。要在 fulda 上用，得用 conda 编译器另编一份。
- 溢出那一步以及之后到下一次提交之间的步，仍然是用截断的边算的：积分照样推进，只是不再被提交。作业停下后，用更大的容量重新导出，再从上一个有效 checkpoint 续跑。
