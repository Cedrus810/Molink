# JAX MLP 底座任务 6：fulda 5090 上 DPA4 计时 + nsys（2026-11-25）

用户 2026-11-25："任务 6 现在跑起来告诉对面"。计划：`docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md` 任务 6。
跑前、跑完都通知了 openmm-es-86（对方回复跑的时候不用 fulda）。

## 0. 怎么跑的

- 脚本：`run_fulda.sh`，在 fulda 上用 setsid nohup 跑，PID 记在 `pids.txt`。脚本依次做 jaxc、check、计时、nsys。
  - 13:25:51 开跑，13:29:14 结束，exit 0。
  - 启动前 fulda：load 0.00，GPU 0 %、2 MiB，没有计算进程。
  - 输出在 `out/`。
- 体系：306 原子水，立方盒 1.5 nm，mixed 精度。
- 模型：任务 3 导出的 `new_cubic`（不压实，C 46665）和 `new_cubic_c2`（压实，C2 15837）。
  - 拷到 `models/full`、`models/c2`，在 fulda 上用 jaxc 编成 sm_120 的 `.pjrt`，每个 33 s。
  - 导出时 matmul 精度是 highest（避开 11-19 遇到的 TF32 问题）。
- 依赖（都是只运行，没有装或改任何东西）：

| 用途 | 用的是什么 |
|---|---|
| JAX 路 | 插件 `build/async-20261124T204854`（同步模式）；模块 `experiments/2026-11-25_jaxmlp_base/build/libmolink_jax_mlp.so`；环境是 180 的 openmm_dev 副本 |
| shim | 新版（带 `cuCtxCreate_v4`），JAX 和 DeepmdForce 两边都开 |
| DeepmdForce | 11-19 在 fulda 上冻结的 `frozen_dpa4_mini_graph_t2_sm120.pt2`；OpenMMML-DPA4C 的 `build/python`；环境 openmm_dpa4c |

- 计时协议，三项完全相同（`bench.py time`）：
  - md 构型，300 K 初速，seed 2026，Verlet 0.5 fs；
  - 预热 20 步，然后 100 步 × 3 轮，取中位数；
  - 三项交替跑两遍，看前后有没有漂移。
- **与计划不同**：计划写的是"DPA4 cubic"。这里用的是同一立方盒里的 md 构型并加了初速，和 11-19 DeepmdForce 对照脚本的协议一样，为的是三项可比。任务 3（180）用的是 cubic 构型、不加初速。

## 1. 正确性（`out/check.txt`，5090）

| 构型 | 压实对不压实 max\|dE\| / max\|dF\| | 2 × 运行间噪声 | 结果 | 两种导出与 CPU float32 参照之差 max\|dE\| / max\|dF\| |
|---|---|---|---|---|
| cubic | 8.2e-4 / 9.8e-3 | 1.7e-3 / 2.2e-2 | PASS | 1.5e-3–2.0e-3 / 5.7e-2（max\|F\| 1.49e4） |
| md | 6.9e-4 / 2.4e-3 | 9.7e-4 / 4.9e-3 | PASS | 7.1e-4–9.5e-4 / 5.4e-2（max\|F\| 4881） |

- 判据同任务 3：压实与不压实之差不超过运行间噪声的 2 倍。
- 与 CPU 参照之差只打印、不判。它和 11-19 那轮 highest 精度 PASS 时同量级（cubic 2.5e-3 / 5.8e-2，当时比的是 deepmd 参照），远小于 TF32 出错时的量级（max\|dF\| 22），所以 5090 上没有出现 TF32 那类错误。
- 320 步之后的总能量，三项分别为 −20471937.879 至 −20471937.887，彼此相差 < 0.01 kJ/mol。

## 2. 计时（`out/time.txt`，ms/步，中位数；括号里是 3 轮各自的值）

| | 第 1 遍 | 第 2 遍 |
|---|---|---|
| JAX 不压实 | 14.341（14.368 / 14.341 / 14.305） | 14.342 |
| **JAX 压实** | **5.122**（5.122 / 5.119 / 5.122） | **5.121** |
| DeepmdForce（`.pt2` 2 档） | 5.048（5.065 / 5.039 / 5.048） | 5.051 |

- 5090 上，压实后的 JAX 版与 DeepmdForce 持平：只慢 1.4 %，即每步多约 0.07 ms。压实本身让 JAX 版快了 2.8 倍。
- 两遍之间差 ≤ 0.01 ms，没有漂移。
- 与 11-19 的同协议测量一致：DeepmdForce 5.02，JAX 不压实 14.2–14.3。
- 2080 Ti 上压实版仍比 DeepmdForce 慢约 1.8 倍（任务 3：25.5 对 14.3，而且是两次不同的测量）。差距在两张卡上不一样。

## 3. nsys（`out/nsys_*.nsys-rep`、`out/stats_*.csv`）

- 设置：`nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi`；预热 20 步后抓 50 步，共 51 次力评估（50 步加最后一次 getState）。
  - 脚本里 `cuProfilerStart/Stop` 返回 201（调用线程上没有当前 context），但 nsys 日志写了"Capture range started / ended in the application"，抓到的积分 kernel 恰好 50 + 50 次，所以抓取范围是对的。
  - nsys 下每步：JAX 压实 5.22 ms，DeepmdForce 5.42 ms。
- 下表按力评估平均：

| | JAX 压实 | DeepmdForce |
|---|---|---|
| GPU kernel 时间合计 | 5.07 ms | 4.62 ms |
| kernel 次数 | 485 | 747 |
| GPU 空闲 | 很少：抓取区间 260.7 ms 里 kernel 占 256.2 ms | 约 13 %：270.8 ms 里 kernel 占 235.7 ms |
| 发射方式 | 每次评估 1 次 `cuGraphLaunch`（XLA 把整张图放进一个 CUDA graph），主机侧再发约 16 次 kernel | 主机逐个发射：`cuLaunchKernel` 加 `cudaLaunchKernel` 约 750 次，另有约 43 次 `cudaMemsetAsync`、2 次 `cudaDeviceSynchronize` |
| 大头 | gemm fusion（XLA 自己生成的矩阵乘）2.02 ms；scatter fusion（按边求和）1.32 ms；其余逐元素、拼接、归约 fusion 约 1.0 ms；cuBLAS / magma sgemm 约 0.3 ms | `nml_build_edges`（建边表，每次评估调 2 次）1.19 ms；Triton kernel 1.06 ms；sgemm（magma / cutlass）0.98 ms；其余（radix sort、flash bwd 等）1.30 ms |

- **结论（5090）**：
  - JAX 压实版不受发射开销拖累：每次评估走一个 CUDA graph，GPU 几乎一直在算。慢只慢在 kernel 本身，GPU 时间多约 0.45 ms，主要是 gemm fusion 和 scatter fusion。
  - DeepmdForce 的 kernel 时间少，但 GPU 有约 13 % 在空等（主机逐个发射、加上同步）。两边的每步耗时因此扯平。
  - DeepmdForce 每次评估有 1.19 ms 花在建边表上；JAX 版直接用 OpenMM 的邻居表，没有这一项。

## 未确认（Claude 推断）

- 2080 Ti 上压实版仍慢约 1.8 倍、5090 上却持平，可能的原因是 XLA 在两张卡上的 gemm / scatter 代码生成不同，或者 2080 Ti 上 DeepmdForce 的发射开销占比更小。180 上没有 nsys，所以没拆。
- 想让 JAX 版再快，看起来要从 scatter fusion（按边求和，可能是原子加）和 gemm fusion 下手。计划写明本任务不提速。
- `cuProfilerStart` 返回 201 不影响抓取范围的判断，依据只有 nsys 日志和积分 kernel 次数，没有查 nsys 的机制。
