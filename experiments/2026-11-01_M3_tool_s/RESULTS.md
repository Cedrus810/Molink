# M3 结果：Tool S C ABI 模块挂到 MOLINKForce（2026-11-01，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.2。脚本 `run_m3.sh`；本次运行 `runs/20261101T055334/`（`summary.txt`、各测试原始输出、构建日志）。
跑前负载 6.7 / 80 线程，GPU 0% 无计算进程；无 shim；Kokkos 用 molink 内的拷贝。

## 结果

| 测试 | 结果 | 对照 |
|---|---|---|
| `test_tool_s_cuda`（新） | **41 PASS / 0 FAIL**，exit 0 | 三方对拍：Reference CEF / CUDA CEF / CUDA `MOLINKForce("abi.tool_s")` |
| `test_kokkos_force_cuda`（回归） | 83/83 | 与 M2 全文 0 行不同 |
| `test_kokkos_force`（Reference 回归） | 17/17 | 与 M2 全文 0 行不同 |
| `test_plugin_load`（Reference 回归） | 3/3 | 与 M2 只差 1 行：首行打印的插件构建路径（m2 / m3 目录不同） |

`test_tool_s_cuda` 覆盖：single / mixed / double × 真空 × {初始、`updateParametersInContext`、500 步后} 的能量与力；forces-only / energy-only 与 both 逐位一致；force group 隔离（只求 group 0 时差 0）；周期体系被拒、未给模块库被拒（都在建 Context 时报错，信息明确）。

Tool S 模块 `ldd`：`libcudart.so.12 => openmm_dev/lib`（与插件同一份）。

## 读法

- 能量、力在三种精度下都在判据内。single、mixed 下 Tool S 的误差不大于原生 CEF。
- **double 下 Tool S 比原生 CEF 差**（500 步后力 8.4e-5 vs 1.2e-5，约 7 倍）：能通过，靠的是按 float 数据类型推出的舍入上界（1.4e-4），不是"2 × 原生"。原因是 Tool S 契约规定坐标 / 力为 float（与 CPU 变体一致），double 档的精度被模块数据类型限住。用户 2026-11-01 决定 FP64 明确不做（MD 以 fp32 为主），见 `docs/TODO.md`。

## 修掉的已知问题（tool_s_cuda.cu）

能量归约进 `energy_s`；`wait` 事件逐个 `cudaStreamWaitEvent`；`destroy` 只释放模块自有内存；`ref_positions` 不再用默认流镜像；bind 校验与 B1 消费对齐 CPU 版。上表的 41 条通过覆盖了能量路径与重复 bind/enqueue（每步一次，500 步）；`wait` 事件这次调用方传 0 个，**事件路径未被测试覆盖**。

## 未做

- 周期体系（现在是拒绝；正确做法要处理 `posCellOffsets`）。
- nsys 逐步零拷贝检查；性能。
- `abi.tool_s` 的 Reference 平台后端。
