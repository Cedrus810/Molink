# MOLINKForce 异步执行冒烟（2026-11-24；构建 181，测试 180 2080 Ti + fulda 5090）

设计稿 `docs/MOLINK_ASYNC_EXECUTION_DESIGN.md`。用户 2026-11-24："然后 你那面计划  往后挂着 先解决 openmm-es的问题"；"然后 你给 fulda 跑  然后 你跑完了对面准备全量"；"好了  你继续修bug"。
需求来自 openmm-ES（openmm-es-1f 转告，说是用户让转的）：MOLINK 链与 OpenMM 自身力计算并行，可选开关、默认关、对任何模块通用。
改动前源码快照 `src_before/`。最终构建 `projects/openmm-kokkos/build/async-20261124T174236`。

## 0. 改了什么（`projects/openmm-kokkos/` 下）

| 文件 | 改动 |
|---|---|
| `src/MOLINKForce.h` | `setAsyncExecution(bool)` / `getAsyncExecution()`，默认 false |
| `src/MOLINKForceProxy.cpp` | 开着时写 `asyncExecution` 属性（关着时 XML 逐字不变），读时缺省 false |
| `python/molinkforce.i` | SWIG 两个方法（参数名不用 `async`，Python 关键字） |
| `src/backends/MolinkCudaBackend.h` | `MolinkCudaBindings` 加 `forceTarget` / `energyTarget`（空 = OpenMM 缓冲）；后端加 `supportsScatterTarget()` |
| `src/backends/AbiToolSCuda.cpp` | scatter 写到 bindings 指定的目标；`supportsScatterTarget() = true` |
| `src/CudaCalcMOLINKForceKernel.{h,cpp}` | 异步路径：侧流（非阻塞）、fork / join 事件、私有力（64 位定点）/ 能量缓冲；gather 在主流上、分叉之前；汇合 `AsyncJoin`（post-computation，主流上整数原子加） |

## 1. 最终结果（构建 `async-20261124T174236`）

体系：DHFR（PME、HBonds），一个合并 Force（KERNELCRAFT + ost_geom_bias 0.8.16，含 hydration / q6 OpenMM 邻居表）+ 第二个 KERNELCRAFT Force；sync / sync2 / async 三个 Context，`DeterministicForces=true`；`async_real.py`。

| 项 | 180（`runs/20261124T174236/`） | fulda（`runs/20261124T174236-fulda/`） |
|---|---|---|
| 已有 C++ 测试 4 个 | 全 PASS（与旧构建只差日志里的构建目录名和随之变化的 XML 字节数） | 同左 |
| 力：初始、各 groups 子集、只要力、setParameter 后、读 checkpoint 后 | mixed / double 全部逐位相同 | 同左 |
| 坐标：Langevin 200 步；setParameter + 读 checkpoint + 100 步 | 逐位相同 | 逐位相同 |
| 只含 MOLINK 的 groups 能量 | 0 ulp | 0 ulp |
| 全体系能量 | 4–16 ulp，sync 对 sync2 本身 0–24 ulp | 同量级 |
| 序列化来回 | 开关写 / 读正确；两份 XML 新建 Context 力逐位相同 | 同左 |
| 汇总 | 1 项 FAIL：mixed groups [0] 能量 8 ulp，见下 | **ALL PASS**（exit 0） |

180 那 1 项 FAIL：groups [0] 只含 OpenMM，MOLINK 那次根本没算，异步不可能影响它；sync2 碰巧 0 ulp 使判据成了 4 ulp。判据随后改为"本精度 sync 对 sync2 的最大差"（`async_real.py` 文件头），fulda 那次用的是改后的判据。

计时（同一 Context，3 轮 × 2000 步，中位数，冒烟读数）：

| | sync | async | 省 |
|---|---|---|---|
| fulda 5090 mixed | 520.0 µs/步 | 488.6 | **31.4（6.0%）** |
| fulda 5090 double | 2369.9 | 2036.3 | 333.6 |
| 180 2080 Ti mixed | 1141.9 | 1124.9 | 17.0 |
| 180 2080 Ti double | 7443.2 | 7148.9 | 294.4 |

## 1b. openmm-ES 在 PTP1B 上的实测（对方告知，本窗口未核实）

openmm-es-49 2026-11-24 20:13 告知：fulda 5090，mixed，本构建 `async-20261124T174236` + ost_geom_bias 0.8.17 v5；nsys，3000 步跳过前 300，每步墙钟中位数 µs，每个数只跑一次。

| 层 | sync | async | 省 |
|---|---|---|---|
| C1 | 192.1 | 184.7 | 7.4 |
| C2 | 202.9 | 187.5 | 15.4 |
| C3 | 206.7 | 192.7 | 14.0 |
| C3 + cvpath | 214.2 | 199.2 | 15.0 |
| C3 + pathmsd | 211.2 | 199.1 | 12.1 |
| C5 | 223.2 | 216.7 | 6.5 |

- 对方 181 上 C5 开 / 关异步：能量、力逐位相同。
- C5 省得比对方原先推算的（最多约 50 µs）少；C5 异步的 p10 199.9、中位数 216.7，分布宽，原因没查（对方）。nsys 在 `openmm-ES/experiments/2026-11-24_layer_streams/nsys_async/async{0,1}/v8_C5/prof.sqlite`。

## 1c. 侧流高优先级选项（`setAsyncStreamHighPriority`，构建 `async-20261124T202508`，180 `runs/20261124T202508-hp/`）

openmm-ES 2026-11-24 提（openmm-es-49 说用户对他们说"可以 把需求丢给对面"）：C5 开异步后 MOLINK 链成关键路径，被 nonbonded / PME 挤压（hydKernel 13.7 → 54.8 µs），所有流优先级都是 0。
做法：开着时侧流用 `cuCtxGetStreamPriorityRange` 的 greatest 建；默认关；只在开着时写 XML `asyncHighPriority`。

- 正确性（async 两个 Force 都开高优先级）：力全部逐位相同（初始、各 groups、setParameter 后、读 checkpoint 后），200 步与读 checkpoint + 100 步坐标逐位相同，序列化 PASS。
  唯一 FAIL：mixed 200 步后全体系能量 24 ulp（判据 2 × 本精度已见最大噪声 8 ulp + 4 = 20）；以前的运行里 sync 对 sync2 本身到过 24 ulp，力逐位相同，属判据偏紧，不是错误。
- 计时（2080 Ti，DHFR，冒烟读数）：mixed 同步 1115.1 → 异步高优先级 1040.4 µs/步，**省 74.6**（普通优先级时省 17.0）；double 7416.0 → 7439.3，慢 23.2。
- PTP1B C3 / C5 由 openmm-ES 在 fulda 上测（构建已交）。
- openmm-ES 在 fulda 上测（对方告知，未核实；5090，async 开，构建 202508，每步墙钟中位数 µs，各一次）：C3 侧流普通 / 高优先级 × 模块 v5 / v6 = 192.8 / 192.7 / 192.6 / 192.3，C5 = 216.6 / 216.7 / 216.7 / 216.6，**优先级无效**。
  对方解释：computeNonbonded 一开跑 block 就占满 170 个 SM，优先级不抢占，MOLINK 分支只拿剩余资源；随后 pairReduce → scatter 的串行尾巴在空闲 GPU 上跑。与 180 DHFR 上的结果不同，效果随体系、卡而变。

## 1d. 去掉私有缓冲清零（构建 `async-20261124T204854`，180 `runs/20261124T204854-hp/`，高优先级开）

openmm-ES 在 C5 时间线里看到侧流开头一个 1,168,128 B 的 memset（= 3 × padded 48,672 × 8 B，私有力缓冲）在争用下要 11 µs，挡在模块前面。
改法：异步时 scatter 写私有缓冲改为直接存（每行只有一个线程写；存的值与"原子加到 0 上"逐位相同；能量按模块顺序同一串加法），不再清零；汇合只读本轮写过的部分（includeForces / includeEnergy 同一组标志）。
- 正确性：**ALL PASS**（26 项），力、轨迹（含读 checkpoint）开 / 关逐位相同。C++ 测试与旧构建只差路径与字节数；`test_abi_module_cuda` 里一条 `[FAIL] abi.tool_s needs setModuleLibrary` 在旧构建同样出现（本 runner 没给 tool_s 库路径），不是本次引入。
- 计时（2080 Ti，DHFR）：mixed 1120.0 → 1032.2 µs/步，**省 87.8**（1c 是 74.6）；double -4.2（持平）。
- openmm-ES 在 fulda 上测（对方告知，未核实；5090，async 开、侧流普通优先级，每步墙钟中位数 µs，各一次）：
  C5 模块 v5 205.0 / v7 203.0（构建 202508 时 216.6 → 去掉清零**省 11.6**）；C3 v5 188.7 / v7 190.3（202508 时 192.8 → 省 4.1）。
  对方 181 上 C5（204854 + v7）开 / 关异步：能量、力逐位相同。
  对比同步（§1b：C5 223.2、C3 206.7）：C5 约省 18–20 µs（约 8–9%），C3 约省 18 µs。
  对方 C5 v7 时间线：模块分支现在在 nonbonded 之前开跑；关键路径变成模块内的串行尾巴 pairReduce → scatter（geomBias 单 block 29.7 µs），join 前有一段 140 → 152.5 µs 的空隙，对方还没查。

## 1e. openmm-ES 完整作业实测（对方告知，未核实；2026-11-25 10:46）

PTP1B 完整 api.Job（C3 + OPES），fulda 5090，构建 `async-20261124T204854` + ost_geom_bias 0.8.19，同步 / 异步交替 3 轮：
循环吞吐 3802 → 4116 步/s（263.0 → 243.0 µs/步，**+8.3%**，轮间差 ≤ 0.2%）；55k 步的 Job.run() 17.6 → 16.4 s。
细节在 `openmm-ES/experiments/2026-11-25_ptp1b_job_async/RESULTS.md`。对方的 test_molink_async 3 项（开 / 关逐位、跨开关续跑）在 fulda 上通过。

追加（对方告知，未核实；2026-11-25 11:05，fulda 5090，循环吞吐）：复合作业（2 张 OPES 表 + wall = 3 个 MOLINKForce）同步 3255 → 异步 3666 步/s（+12.6%）。
对方说复合作业的 CV 比 C3 少（没有 contacts / coordination，另有 2 个 cvpath），每步却慢约 44 µs，认为多个 MOLINKForce 时每个 Force 的固定开销不小；
分析完可能提"一个模块带多张表"（M4）的需求。

nsys 拆分（对方告知，未核实；2026-11-25 11:12，fulda 5090，复合作业同步，取中位步；细节在 `openmm-ES/experiments/2026-11-25_ptp1b_job_async/RESULTS.md`"composite 的额外开销在哪"）：
- 3 条链（wall / op 表 / os 表）先后执行，跨度 17.8 / 34.7 / 20.5 µs；C3 作业只有 1 个 Force，1 条链，跨度 58 µs。
- 每步合计，复合作业对 C3 作业：
  - gatherKernel：发射 3 次共 13.2 µs（每次 4.4），C3 发射 1 次 6.3 µs；
  - geomBiasKernel：3 次共 29.9 µs，C3 21.4 µs；
  - scatterKernel：3 次共 5.8 µs（每次 1.9）；
  - 另有 3 次 583,824 B 的力缓冲 memset，每次 0.6–1.1 µs。
- 复合作业比 C3 作业每步慢约 22 µs，普通步和邻居表步都是：229.5 对 207.2，318.8 对 296.3。C3 的 CV 更多，所以对方认为这 22 µs 约等于多出 2 个 Force 的固定开销。
- 另外约 20 µs 出在每 500 步的段边界（复合 48.6 对 C3 28.4 µs/步）。对方说这部分在他们那边（readout / 表提交 / Sidecar），与 M4 无关。
- 对方估计：M4 在这个作业上最多省约 22 µs/步（307 的约 7%），另外 dwpd 也不用算两遍。做不做由用户定。

## 2. 施工中修过的（都在冒烟里发现）

1. **私有能量缓冲大小**（构建 `async-20261124T122138`）：在 kernel initialize 时按 OpenMM energyBuffer 的元素大小分配，那时 energyBuffer 还没分配，读成 4 字节；double 写进去高 4 字节不清零，能量随评估次数累加（2×、3×…）。改为固定 8 字节、执行时定类型。定位：`probe_energy.py`、`probe_energy2.py`（带临时调试读回，已删）。
2. **gather 改在主流、分叉之前**（构建 `async-20261124T124007` 上发现）：setParameter + loadCheckpoint 后 100 步坐标分叉（sync 对 sync2 不分叉）。`probe_diverge.py` 逐步拆：
   - 只挂 KERNELCRAFT、只挂 ost、两个 KERNELCRAFT Force：600 步不分叉；全配置不读 checkpoint：600 步不分叉；
   - 与 setParameter 无关；checkpoint 在 250 步建、走 5 步再读（读回撤销了一次 OpenMM 原子重排）才分叉，在 260 步建则不分叉；
   - 读回后第一次力评估只有含 ost 的组错，下一次就对；关掉邻居表照样错（不是邻居表）；
   - 换成绝对坐标谐和约束模块（abi_probe）同样复现：力差 7e-7、在 float 坐标舍入量级 → 模块拿到的坐标差 1–2 个末位；
   - gather 挪到主流、分叉之前后，同一探针逐位相同。最终 A/B 两台机器都验证过（§1）。

## 未确认（Claude 推断）

- gather 在侧流时为什么会拿到不同的坐标表示：推断是那次评估里分叉之后主流上有 OpenMM 的工作改写了 gather 读的数据（posq 的表示），没查是哪一步。
- 省下的时间取决于 nonbonded 段和 MOLINK 链谁长；PTP1B C5 没测（openmm-ES 推算最多约 50 µs，已把构建和用法交给他们自己测）。
- 开异步后 ost_geom_bias 0.8.16 首次 enqueue 里那一处同步 `cudaMemset`（openmm-ES 告知，Steinhardt 配置才走到）与侧流没有顺序保证；本次测试初始力逐位相同，没观察到影响。
