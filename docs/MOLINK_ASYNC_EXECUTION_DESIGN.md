# MOLINKForce 异步执行：MOLINK 链与 OpenMM 自身力计算并行（设计稿，2026-11-24，kasuga 窗口 molink-ea）

> **状态：Claude 起草并实施（2026-11-24）。** 用户 2026-11-24："然后 你那面计划  往后挂着 先解决 openmm-es的问题"。
> 需求来自 openmm-ES（openmm-es-1f，说是用户让转告的；本窗口未直接收到用户原话），要求"保持 molink 的通用性"。
> 结果与证据：`experiments/2026-11-24_molink_async/RESULTS.md`。冒烟中改过两处：私有能量缓冲大小（§2）、gather 改在主流（§2）。

## 0. 需求（openmm-ES 转告，要点）

- 证据（对方实测，本窗口未核实）：fulda 5090，PTP1B C5，nsys（`openmm-ES/experiments/2026-11-24_layer_streams/nsys/m0817/v8_C5/`）。MOLINK 链约 100 µs，和 computeBonded 7.5 µs、computeNonbonded 53.1 µs 完全串行；推算每步最多省约 50 µs（约 20%），没测。
- 要求：可选开关，默认关；关着时行为和现在完全一样；对任何模块通用，模块 ABI 不动；结果不变。

## 1. OpenMM 36a30cb 的执行顺序（据 GitHub 源码，2026-11-24 子 agent 读）

`ContextImpl::calcForcesAndEnergy`：`beginComputation` → 各 ForceImpl 的 `calcForcesAndEnergy` → `finishComputation`（结果无效时整次重算）。
- `beginComputation`（`CudaKernels.cpp`）：`clearAutoclearBuffers` → `updateGlobalParamValues` → 各 pre-computation → `nb.prepareInteractions(groups)`（建邻居表）。
- `finishComputation`：`BondedUtilities::computeInteractions` → `NonbondedUtilities::computeInteractions` → 各 post-computation（返回值加进总能量）→ `distributeForcesFromVirtualSites` → `reduceEnergy`。
- PME 单独队列时，`gridInterpolateForce` 用 `ATOMIC_ADD` 写力缓冲（`pme.cc` 的 `USE_PME_STREAM` 分支）；不单独队列时是普通 `+=`，但那时在主流上。

## 2. 设计

**分叉点放在 MOLINKForce 自己的 `calcForcesAndEnergy` 里，不放在 pre-computation。**
这时邻居表已经建好（`prepareInteractions` 在所有 ForceImpl 之前），所以用 OpenMM 邻居表的模块也能放到侧流上，不需要另加"依赖声明"。这一点与 openmm-ES 建议的第 2、5 条不同。
并行窗口：从 MOLINKForce 的 `calcForcesAndEnergy` 开始，到 post-computation 结束。这段时间里主流上在跑排在它后面的 ForceImpl、bonded 和 nonbonded。

| 时刻 | 主流（OpenMM 当前 stream） | 侧流（本 Force 自建，非阻塞） |
|---|---|---|
| MOLINKForce `calcForcesAndEnergy` | **gather（取坐标）** → 记事件 fork | 等 fork → 清零私有力 / 能量缓冲 → 各模块 enqueue（含邻居表转换）→ scatter 到**私有**缓冲 → 记事件 join |
| 之后的 ForceImpl、bonded、nonbonded | 照常 | （并行） |
| 本 Force 的 post-computation | 等 join → 一个 kernel 把私有力原子加进 OpenMM 力缓冲、私有能量加进 `energyBuffer[0]` | — |

- **开关**：`MOLINKForce::setAsyncExecution(bool)` / `getAsyncExecution()`，默认 false。关着时走原来的代码路径，一行不变。
  序列化时只有开着才写 `asyncExecution` 属性，所以关着时 XML 逐字不变；读的时候缺省为 false。
  只对在 OpenMM context 里执行的后端（`abi.module`、`abi.tool_s`）生效；Kokkos 后端本来就自带桥接，开关对它不起作用。
- **gather 留在主流上、分叉之前**（2026-11-24 冒烟中改）：最初 gather 也在侧流上。loadCheckpoint 撤销一次 OpenMM 原子重排之后的第一次力评估，
  模块拿到的 float 坐标与同步时差 1–2 个末位（只挂绝对坐标谐和约束模块时，力差 7e-7、坐标差在 float 舍入量级），轨迹从下一步开始分叉；
  gather 挪到主流后逐位相同。推断：那次评估里，分叉之后主流上有工作改了 gather 读的数据（posq 的表示），侧流上的 gather 与它抢读；具体是哪个 OpenMM 步骤没查。
  gather 是一个轻 kernel，放在主流上只少重叠一小段。
- **侧流优先级**（2026-11-24 加，openmm-ES 提）：`setAsyncStreamHighPriority(true)` 时侧流用设备允许的最高优先级建，只改调度、不改结果；默认关，XML 只在开着时写 `asyncHighPriority`。证据 RESULTS §1c。
- **私有缓冲不清零**（2026-11-24 改，openmm-ES 在 C5 时间线里看到 1.17 MB 清零被挤到 11 µs）：异步时 scatter 直接存进私有缓冲（每行一个线程），汇合只读本轮写过的部分；与原子加到 0 上逐位相同。RESULTS §1d。
- **私有缓冲**：力是 64 位定点，布局和 OpenMM 的力缓冲相同（3 × paddedNumAtoms）；能量 1 个元素，类型与 `energyBuffer` 相同。scatter kernel 不改，只是目标指针换成私有缓冲（`MolinkCudaBindings` 加 `forceTarget` / `energyTarget`，空指针表示写 OpenMM 的缓冲）。
- **为什么汇合要放在主流上**：OpenMM 有的 kernel 对力缓冲做非原子的读改写（例如不单独队列的 PME 的 `+=`、CustomCVForce 的 `ADD_FORCES`）。如果侧流直接往 OpenMM 力缓冲里加，会和它们抢写。放在主流上加，就和 OpenMM 自己的 kernel 处境相同。
- **结果**：
  - 力：私有缓冲里是若干个 2^32 定点整数的和，汇合时整数原子加进 OpenMM 力缓冲。整数加法和顺序无关（模 2^64），所以开关前后的力应当**逐位相同**；力相同，轨迹也应当逐位相同。
  - 能量：加进 `energyBuffer[0]` 的时刻变了（从 bonded / nonbonded 之前变成之后），double 加法顺序不同，末位可能不同。所以能量只要求在舍入范围内一致，不要求逐位相同。
- **groups**：本 Force 的 group 不在本次 groups 里时，`calcForcesAndEnergy` 早退、不分叉；post-computation 看到没有待汇合的工作，直接返回 0。
- **报错**：模块 bind / enqueue 的错误在分叉时（host 端）照旧立刻抛出，语义不变。
- **生命周期**：post-computation 归 OpenMM 的 context 所有，kernel 析构时只把共享状态标成失效，照搬 `NeighborPostCheck` 的做法。
- **结果无效重算**（例如邻居表溢出）：每一轮都是"分叉 + 汇合"成对出现，不会跨轮残留。

## 3. 验收（180，2080 Ti，冒烟）

1. 已有 C++ 测试（`test_multi_module_cuda`、`test_neighbor_pairs_cuda`、`test_abi_module_cuda`、`test_molink_serialization_cuda`）全部通过，输出和旧构建相同（去掉耗时行）。
2. 真实负载：沿用 M-B 冒烟的体系和模块（`experiments/2026-11-22_mb_real_multimodule/mb_real.py`）：DHFR，一个 MOLINKForce 挂 KERNELCRAFT 模块 + ost_geom_bias，后者含 hydration、q6 邻居表。开关两个 Context 对比：
   - 初始力逐位相同、能量差在舍入范围内；
   - Langevin 200 步后坐标逐位相同；
   - `getState(groups=...)` 子集一致；
   - setParameter 之后一致；
   - 两个 MOLINKForce 同时开 async 一致；
   - 序列化来回之后开关保留。
3. 计时：同一负载每步时间，开 / 关各测一次（冒烟级），读数照实写。fulda 上的正式计时交给 openmm-ES（他们有 C5 的 nsys 环境），用前照规矩协调。

## 未确认（Claude 推断）

- 并行能省多少，取决于 nonbonded 段与 MOLINK 链谁长；openmm-ES 说的约 50 µs 是推算，本设计没测。
- CUDA graph 捕获下的行为没测（OpenMM 默认不用 graph）。
