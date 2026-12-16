# 续跑时核对事件调度；SegmentRunner 接入事件调度（2026-12-16）

用户 2026-12-16 转来复核意见，并说“同意吧 继续往下干”。复核原文：“在第 175 步停止后，将更新周期从 100 改为 150，程序仍然允许直接续跑。更新步号变成了 `100 → 300 → 450 → 600`，没有提示运行协议已经改变。”

## 1. `molink run`：事件调度写进运行身份

- `molink/cli.py` 的 `_fp_identity` 新增 `protocol.schedule`，内容是 `EventSchedule.spec()` 规范化后的调度。不给 schedule 时，按 report_interval 生成默认调度，也一并记录。
- 续跑时调度和记录的不一样：退出 1，报出差在哪个字段（例如 `protocol.schedule.update: 100 -> 150`），输出目录不改。
- 12-16 之前写的 identity.json 里没有 `protocol`：只提示 NOTE，其余字段照常比对。
- 回归：`tests/test_run.py::TestForceProviderEventSchedule`
  - `test_schedule_change_on_resume`：复现上面的情形，改调度后退出 1、目录逐字节不变；改回原调度后续跑，update 步号为 200…600。
  - `test_identity_without_protocol`：旧格式的 identity.json 照常续跑。

## 2. SegmentRunner 的 `schedule=`（P0.3 的 SegmentRunner 部分）

- `molink/runtime/segment.py`：
  - 新增可选参数 `schedule={report, update, save}`，写法和 `molink run` 一样，都是绝对步号。
  - 给了 schedule 时，按事件步推进；同一步上依次 report（colvar 行 + 轨迹帧）→ update（local_schedule、local_tables 提交）→ save（checkpoint）。
  - 本次 `run()` 的终点不在 save 表上时，额外写一次 checkpoint，state.json 标 `"scheduled": false`。
  - 所有事件记进 events.csv，续跑时截掉恢复点之后的行。
  - 规范化后的调度记进 identity.json 的 `run.schedule`，续跑时改了调度，或者去掉了调度，都会被拒绝。
- 不给 schedule：行为、state.json、identity.json 都和以前一样（`test_without_schedule_identity_unchanged`）。
- SidecarRunner 有自己的循环（update_stride 流水线），传 schedule 会报 ValueError，没有接入。
- 回归 `tests/runtime/test_segment_schedule.py`，4 passed。夹具同 test_local_tables，用 Reference 平台加 Verlet。
  - report 60 / update 100 / save 250：一口气跑到 600 步，和在 175 步停下、新建 Context 续跑到 600 步相比，colvar.dat、bias_versions.jsonl 逐字相同，最终表逐位相同。
  - 沉积步号是 100…600，没有遗漏，也没有重复；events.csv 只多出第 175 步那一行额外快照。
  - 续跑时改调度被拒绝，输出目录逐字节不变。

## 测试

- `tests.txt`：上面两组的详细输出。
- MOLINK 全量（`tests tests/observer tests/runtime`，`JAX_PLATFORMS=cpu`，kasuga01）：301 passed、15 subtests passed。
