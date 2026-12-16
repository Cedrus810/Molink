# 续跑保护与事件调度：P0.1 / P0.2 / P0.3（2026-12-16）

用户 2026-12-16 贴出底座计划后说："自己顺着补代码去"。计划见 `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` 的"底座 TODO"。

## 修了什么

**P0.1：`molink run` force_provider 路径**（`molink/cli.py`，改前备份 `cli.py.bak_20261216`）

- 修前：state.json 存在、它指的 checkpoint 缺失时，代码落到"从头跑"分支，energies.csv 被重写成只剩表头。
  state.json 或 checkpoint 损坏时直接抛 traceback。方法状态在截断 csv 之后才读。
- 修后：只要 state.json 存在就按续跑处理。由 `_fp_check_resume` 先检查全部输入：
  - state.json 能读、step 有效；
  - 它指的 checkpoint 存在，大小和 sha256 与记录一致，能加载，步号相符；
  - identity.json 一致（见 P0.2）；
  - 进程内方法状态：`local_<step>.npz` 存在、大小和 sha256 一致、方法名与当前一致，并通过各方法的 `validate`；
  - 输出里有方法状态而当前模块没有登记方法时，同样判为不一致。
- 任一项不通过就退出 1，输出目录一个字节都不改。全部通过后才截断 csv、调用方法的 `start`。
- energies.csv 缺失时新建并提示（不拦）。

**P0.2：共用核对与模块身份**

- 新增 `molink/runtime/resume_files.py`：`write_atomic`（先写 tmp 再改名，返回 size / sha256）、`verify`。
  CLI 与 SegmentRunner（含 SidecarRunner）共用。
- 新写的 state.json 都带 `"files": {"checkpoint": {...}, "local" 或 "tables": {...}}`，续跑和 `resume_from` 先核对再加载。
  改前备份 `segment.py.bak_20261216`、`sidecar_runner.py.bak_20261216`。
- CLI 新开的运行写 `identity.json`，记 manifest（name / version / kind / abi）、adapter 与 builder、实例 JSON、
  力下标、进程内方法名。续跑时逐字段比对，不一致就列出变化的字段并拒绝续跑。
  SegmentRunner 原有的 identity.json 检查（T7/T8/T10）不变。
- SidecarRunner：`tables_<step>.npz` 改在截断 colvar 之前读。
- 旧格式（2026-12-16 前写的，没有 `files` / CLI 的 identity.json）：按已有字段照常续跑。
  **限制**：这类输出查不出截断或文件互换。截断的 OpenMM checkpoint 在 Reference 平台上能加载、步号也对，12-07 已实测，
  本次再次遇到。

## 验证

- `tests_guard.txt`：22 passed，11 个 subtest。
  - `tests/test_run.py::TestForceProviderResumeGuard`：每种故障注入后退出 1，目录逐字节不变。故障包括：
    - checkpoint 缺失（恢复文件后续跑，与连续作业逐字相同）；
    - 步号错配、checkpoint 截断一半、同一步换成另一次运行（k = 150）的 checkpoint；
    - state.json 写到一半、state.json 缺 step；
    - npz 缺失、npz 截断、方法状态形状不符（validate）、方法名不同、模块不再登记方法、输出写的时候没有方法；
    - 实例改了（k 200 → 150）。
  - 正常路径：方法状态分两段跑与连续跑一致；旧格式输出照常续跑。
  - `tests/runtime/test_resume_files.py`：
    - 截断 checkpoint、同一步换成另一条轨迹的 checkpoint：拒绝，目录不变；
    - `resume_from` 的较旧 checkpoint 被截断：拒绝，"nothing was changed"；
    - 残留 `checkpoint_300.chk.tmp` / `state.json.tmp`（写入中断）：照常续跑，与连续作业 colvar 逐字相同；
    - 旧 state.json 去掉 files：照常续跑。
- MOLINK 全量：**290 passed**，11 个 subtest（`tests_all.txt`）。
- 真实 GPU 路径（kasuga01，`experiments/2026-12-16_kc_local_metad/k01_20261216T093656/`）：
  `kernelcraft_region` + 本地 MetaD，连续跑 3000 步 vs 1500 步 + 续跑，energies / HILLS / V 逐字节相同。
  state.json 带 `files`，并写了 identity.json。当时这块 GPU 被别的进程占 67%，只影响速度。

## P0.3：通用事件调度

- 新增 `molink/runtime/events.py` 的 `EventSchedule`：
  - 事件分三类：report、update、save。每类给周期（从第 0 步起算的绝对步号），或给显式步号列表。
  - 同一步上的顺序固定为 report → update → save：报告记的是更新之前的状态；保存放在最后，恢复点已经包含这一步的全部事件，续跑不会重做。
- `molink run` force_provider 路径：driver bundle 的 `"schedule"` 给三类事件。
  - 循环每次推进到下一个事件步。update 时调用进程内方法的 `boundary`，save 时写恢复点。
  - 每个事件写进 `events.csv`；续跑时截断到恢复步。
  - 本次调用的终点如果不在 save 表上，仍写一个恢复点，在 state.json 标 `"scheduled": false`，在 events.csv 标 `unscheduled(end)`。
  - 不给 schedule 时与以前相同：每个 report_interval 三类事件都做，最后那段不满的也算一个边界。
  - 行为变化：从不在网格上的步续跑时，下一个事件现在按绝对网格走。例如在 175 停下、report_interval 50，
    以前接着在 225、275 报告，现在在 200、250。
- 改前备份 `molink/cli.py.bak_20261216b`。第一次改动时截取代码块的结束锚点在别的函数里也出现过，
  把一段函数重复了一遍，测试发现后从这个备份恢复、重新应用了改动。
- 测试 `tests/test_run.py::TestForceProviderEventSchedule`：
  - 按计划要求：report 60、update 100、save 250，跑到 600。update 的步号恰为 100…600，无遗漏、无重复。
    第 300 步顺序为 report → update，第 500 步为 update → save。
  - 另一份在第 175 步停下再续到 600：update 序列与连续作业相同；energies.csv 逐字相同；
    events.csv 只多一行 `175,save,unscheduled(end)`。
  - 显式步号列表：事件顺序正确。坏 schedule（周期 0、缺 save、未知事件、负步号）退出 2。
- MOLINK 全量 **292 passed**（`tests_all_p03.txt`）。kasuga01 真实路径 `k01_20261216T094320/` 续跑 PASS（不给 schedule，走默认）。
- SegmentRunner 仍是固定段长加 checkpoint_every，没有接 EventSchedule。

## 没做

- sha256 给每次 checkpoint 增加的耗时没有测。
- CLI 里平台 / 精度的变化不单独比对：跨平台的 OpenMM checkpoint 本身加载不了。
