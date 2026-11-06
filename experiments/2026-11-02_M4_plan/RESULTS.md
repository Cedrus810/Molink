# M4 结果：MOLINK IR 描述插件任务、按计划执行（2026-11-02，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.3。运行目录 `runs/20261102T125638/`（`summary.txt`、各测试原始输出、构建日志、`plans/`）。
无 shim；Kokkos 用 molink 内的拷贝。

## 运行经过

- `run_m4.sh`：构建、出计划、Reference 两个测试都做完了；到第二次 GPU 空闲检查时中止（12:59 另一个窗口的 `run_idp.py … lips2_smoke` 占了 GPU 0，不是我的，没动它）。`console.log`。
- `run_m4_gpu.sh 20261102T125638`：等 GPU 空闲（13:10:58 空闲）后，用同一份构建和计划只跑 3 个 CUDA 测试。`console_gpu.log`。没有重新构建。
- 跑前负载 2.8 / 80 线程。183（GPU 90%，两个作业）和 180（NVML 驱动/库版本不匹配，GPU 用不了）都不可用。

## 结果

| 测试 | 结果 | 对照 |
|---|---|---|
| `test_m4_plan_cuda`（新） | **37 PASS / 0 FAIL**，exit 0 | 计划顺序 vs 手写顺序 |
| `test_tool_s_cuda`（回归） | 41/41 | 与 M3 全文 0 行不同 |
| `test_kokkos_force_cuda`（回归） | 83/83 | 与 M3 全文 0 行不同 |
| `test_kokkos_force`（Reference 回归） | 17/17 | 与 M3 全文 0 行不同 |
| `test_plugin_load`（Reference 回归） | 3/3 | 只差首行打印的构建路径 |

`test_m4_plan_cuda`：

- 数值：`abi.tool_s`、`kokkos.restraint` × single / mixed / double × {初始，500 步后}，group 1 的能量、力，以及 500 步后的坐标，计划路径与手写路径**逐位相同**（30 条）。
- 非法顺序在建 Context 时被拒，报错信息指明原因（6 条）：未知 id、缺任务、重复、scatter 排在 module 前、module 排在 gather 前、restraint 未知 id。

计划（`plans/`）：

| 后端 | MOLINK 给出的顺序 | 依赖来源 |
|---|---|---|
| `abi.tool_s` | gather → module → scatter | legality G3 由读写集推出两条 RAW 边（`abi.tool_s/pos`、`abi.tool_s/forces` / `energy`） |
| `kokkos.restraint` | restraint | 单任务 |

## 开销

- 出计划（Python，一次性，离线）：legality 0.17–0.23 ms，make_plan 0.39–0.42 ms。
- 每步（mixed，300 原子，两个 Context 交替各 7 轮 × 2000 步，中位数）：

| 后端 | 手写 µs/step（轮间极差） | 计划 µs/step（轮间极差） | 计划 − 手写 |
|---|---|---|---|
| `abi.tool_s` | 237.81（0.08） | 237.46（0.04） | −0.35 |
| `kokkos.restraint` | 231.49（0.05） | 232.40（0.04） | +0.92 |

读法：两个后端的差值符号相反，绝对值 ≤ 0.92 µs（约 0.4%），但**比各自的轮间极差大**，所以不能说成"在噪声内"。轮间极差只量了同一个 Context 内的抖动，没量两个 Context 之间的差别；两条路径用的是两个 Context。原因没查。计划路径每步比手写路径多的只是一个 int 向量的循环（restraint 另多一次虚函数调用），这部分代价没有单独测出来。每步约 230 µs 里大部分是已知的两 context 桥接开销（`results/P1-4/CONCLUSIONS.md`，每次力评估约 216 µs），与 M4 无关。

## 未做

- 多 stream 计划；跨 Force 的调度（一个 Force 挂多个后端）。
- 两个后端都没有可重排的余地，计划顺序必然等于手写顺序：M4 只交付了通路，没有性能收益。
- 两个 Context 之间约 1 µs/step 差异的来源。
