# 邻居表：借 OpenMM 的 nonbonded 邻居表给 C ABI 模块用（设计稿）

> **状态：Claude 起草（2026-11-10），用户审过说"可以开工"。** 第 0 步（读 OpenMM 源码核对）已做完，结果见 §1.2；按核对结果改了 §2.2（不再靠 OpenMM 的重建标志缓存对表）和 §2.5（溢出照 OpenMM 自己的做法）。**第 1–3 步已实现，181 冒烟通过（2026-11-10，`experiments/2026-11-10_neighbor_pairs/RESULTS.md`）**；实施时改了 §2.3 的 `neighbor_counts` 格式（见该节）。第 4、5 步是 openmm-ES 的事。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §5.1、§7.3、§13、§16（ADR-003、ADR-004） | 副作用声明（邻居表 cutoff / skin / 重建条件）、内存所有权、"不先写没依据的抽象层"、OpenMM 内部接口与邻居表共享两个未决问题 |
| `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3、§2.4、§2.9 | 标准缓冲区表、create JSON、表格的加法；本设计照同样的方式加缓冲区 |
| `projects/openmm-kokkos/src/CudaCalcMOLINKForceKernel.h` | 插件已经拿着 `CudaContext&`、`atomIndex`、`posq`，邻居表从同一个 context 取 |
| `openmm_dev` 的 `include/openmm/common/NonbondedUtilities.h`、`include/openmm/cuda/CudaNonbondedUtilities.h`、`include/openmm/common/ComputeContext.h` | OpenMM 邻居表与 post computation 的公开头文件 |
| 上游 OpenMM 36a30cb：`platforms/cuda/src/CudaNonbondedUtilities.cpp`、`platforms/cuda/src/kernels/findInteractingBlocks.cu`、`platforms/cuda/src/CudaKernels.cpp:60`–`:90`、`openmmapi/src/ContextImpl.cpp:166`–`:190`、`:302`–`:316` | §1.2 的出处（GitHub 公开源码；施工计划 §51 来源 ③） |
| `/home/ruigengji/openmm-ES/docs/design_molink_leg.md` §3.2 | A5（邻居引擎）、A6（Q4/Q6）、A1 hydration 的计时 |

## 0. 用户原话（2026-11-10，逐字，按时间）

- "看起来 cv 需要邻居列表 你有思路吗"
- "可以1解除挂起  首先openmm 有 源代码 里面好像有接口"
- "理论上 是 这样但是 它是不是更新 啊 然后还有就是  更新频率和速度也有关系 还是说它本身就在vram里"
- "问题是大于cutoff 没有意义啊"
- "你pme 截断了   我缺pme 汉弥敦都不一样有啥意义"
- "对啊 cv里面 好多力直接没了 你算了啥"
- "dmax  设计 100埃没意义啊"
- "对的 设计然后解除挂起"
- "可以开工"

## 1. 事实

### 1.1 本项目与 openmm-ES

| 事实 | 出处 |
|---|---|
| 插件已持有 `CudaContext&`，力评估时已在用 `posq`、`atomIndex` | `projects/openmm-kokkos/src/CudaCalcMOLINKForceKernel.h:8`、`:48` |
| `ComputeContext` 有 `addPostComputation`、`setForcesValid`、`addReorderListener` | `include/openmm/common/ComputeContext.h:337`、`:353`、`:315` |
| openmm-ES hydration（全部 W × L 对，W = 7023，5090）：L = 25 +0.070 ms/步，L = 256 +0.482 ms/步；`r_off` 外严格为 0 | 对方 11-10 消息与 `openmm-ES/experiments/2026-11-10_molink_hydration/RESULTS.md`（本窗口未复测） |
| openmm-ES 的模块现在全部是固定顺序归约、不用原子加；续跑逐位一致是他们的测试项 | 对方 11-10 消息（未核实） |

### 1.2 OpenMM 36a30cb 源码（第 0 步，本窗口逐条读过）

| # | 事实 | 位置（36a30cb） |
|---|---|---|
| 1 | 每个 context 一张表。建表用的 cutoff 是 `maxCutoff = getMaxCutoffDistance()`（所有 `groupCutoff` 的最大值），在 `initialize` 里定一次；建表 kernel 用 `padCutoff(maxCutoff)`，与本次算哪些 force group 无关 | `CudaNonbondedUtilities.cpp` `initialize`（"maxCutoff = getMaxCutoffDistance()"）、`createKernelsForGroups` |
| 2 | padding = 0.08 × cutoff（`usePadding` 默认 true） | `padCutoff` |
| 3 | 重建：每次 `prepareInteractions` 都跑 `findBlockBounds`（先把重建标志清 0）→ 排序 → `sortBoxData`（任一原子相对 `oldPositions` 移动超过 PADDING/2，或 `forceRebuild`，就置标志并清零计数）→ `findBlocksWithInteractions`（标志为 0 直接返回；重建时最后把 `oldPositions` 更新为当前坐标）。全部在 GPU 上 | `findInteractingBlocks.cu:101`、`:173`–`:184`、`:299`、`:540`–`:541` |
| 4 | 只有 `(forceGroups & groupFlags) != 0` 才准备表；`groupFlags` 由 `addInteraction` 置位，源码为空也置位 | `prepareInteractions` 首行；`addInteraction` |
| 5 | `addInteraction` 约束：全 context 的 `usesCutoff`、`usesPeriodic` 必须一致；同一 force group 内 cutoff 必须相同 | `addInteraction` 开头三个 throw |
| 6 | 时序：`beginComputation` 里先 `prepareInteractions`（在所有 ForceImpl 之前），`finishComputation` 里 `computeInteractions` → 同步计数事件 → `updateNeighborListSize`；溢出时扩容 1.2 倍、`forceRebuildNeighborList = true`、`setForcesValid(false)`，`ContextImpl::calcForcesAndEnergy` 的循环因此整次重算 | `CudaKernels.cpp:63`–`:90`；`CudaNonbondedUtilities.cpp` `computeInteractions`、`updateNeighborListSize`；`ContextImpl.cpp:302`–`:316` |
| 7 | 初始化顺序：`ContextImpl::initialize` 先逐个 `forceImpls[i]->initialize`（MOLINKForce 的 kernel 在这里初始化），之后 `integrator.initialize` → `cc.initializeContexts()` → `nonbonded->initialize(system)`。所以在 MOLINKForce 的 kernel 初始化里调 `addInteraction`，赶得上 | `ContextImpl.cpp:166`–`:190`；`CommonKernels.cpp:3058` 等；`CudaContext.cpp:441` |
| 8 | 格式：块大小 `TileSize = sizeof(tileflags)*8`（32）；只存一半（`block2Base = block1+1`）；与 x 块有排除关系的 y 块不进主表（含对角块），这些块在 `exclusionTiles` 里、在 `initialize` 时按原子号静态确定；主表 `interactingTiles[t]` = x 块号，`interactingAtoms[t*32+k]` = y 侧原子，不足填 `NUM_ATOMS`；另有 `singlePairs`（int2）；`interactionCount[0/1]` 是块数 / 单对数。原子号是 context 内部（重排后）的顺序 | `CudaContext.cpp:83`；`findInteractingBlocks.cu:213`、`:362`、`:426`、`:500`–`:533`；`initialize` 的 exclusion 部分 |
| 9 | 主表块的写入位置用 `atomicAdd(&interactionCount[0], …)` 分配，所以表内顺序每次重建可能不同 | `findInteractingBlocks.cu:500`、`:526` |
| 10 | OpenMM 的力用 64 位定点原子加 | `nonbonded.cu:35`–`:39` |
| 11 | 扩容时直接改写死的参数位置（`forceArgs[7]`、`[17]`、`[19]`，`findInteractingBlocksArgs[6]`–`[8]`） | `updateNeighborListSize` |
| 12 | NonbondedForce 不用 cutoff 时 `useCutoff` 为 false，不建任何表 | `initialize`（`if (useCutoff)`）、`prepareInteractions`（`if (!useNeighborList) return`） |

**核对中发现的问题**：重建标志在**每次** `prepareInteractions` 开头清 0（第 3 条）。如果一步里先只算别的 force group（多时间步积分器的内层、或单独 `getState(groups=…)`），在那一次重建了，下一次算 MOLINK 所在组时标志已经是 0。原设计 §2.2"只在标志为 1 时才转换、否则沿用上次对表"会因此用到过期的对表。`oldPositions` 没有公开的 getter，也不能拿来判断。所以改成每次都转换（§2.2）。

## 2. 设计

### 2.1 物理上的约定（用户 2026-11-10 的讨论结论）

- CV 必须声明 `d_max`，开关函数在 `d_max` 处函数值与导数都平滑地到 0。这样 `d_max` 以外的梯度精确为 0，用邻居表算出的偏置力就是 −∇U(CV) 的精确值，和遍历全部对只差浮点求和顺序。
- 无限长尾的开关函数不能用邻居表（一刀切会丢力、造成能量跳变），继续走全部对的实现。
- `d_max` ≤ 表的 cutoff（不加 padding 的 `maxCutoff`）。实际 CV 的 `d_max` 远小于力场 cutoff（用户："dmax  设计 100埃没意义啊"），这条只作为报错存在：不满足时 create 失败并说明原因，不悄悄截断。

### 2.2 分工：runtime 每次转格式，模块只看简单的对表

不把 OpenMM 的内部格式交给模块（模块是独立编译的 `.so`，OpenMM 换版本只改插件一处）。

- **runtime（MOLINK 插件）每次力评估、在模块之前**跑转换：
  1. 预先按当前原子排序做一张"每个原子属于哪个组"的标记（重排时由 reorder listener 更新），以及每个块"含不含组内原子"的标记。
  2. 遍历 `exclusionTiles`、主表的块、`singlePairs`，先按块标记跳过不含组内原子的块，再逐对检查组成员，挑出的对用 `atomIndex` 换成 system 序，写进紧凑的对表。
  3. 对表是 OpenMM 表的子集，仍是超集（包含 padding 内的对），模块自己按 `d_max` 查距离。
- **不缓存**：每次都转换，正确性不依赖 OpenMM 的重建标志（§1.2 末段）。代价是每步扫一遍块表，按块标记筛掉大部分。它有多贵，第 4 步实测；如果太贵，再考虑"只在 MOLINK 组和 nonbonded 组总是一起算时才缓存"这类受限的优化。
- **模块**：从标准缓冲区读对表，逐对算；周期最小镜像用现有的 `box`。

### 2.3 接口（照表格 §2.9 的加法）

```cpp
int  f.addNeighborList(name, groupA, groupB, d_max);   // 建 Context 前调用; groupB 为空 = A 组内部所有对; 返回下标
```

| 新标准缓冲区 | 方向 | 位置 | 类型 / 形状 | 语义 |
|---|---|---|---|---|
| `neighbor_pairs` | 读 | device | int32[2·C] | 所有邻居表的对首尾相接，system 序，每对 (i, j)，A 组在前 |
| `neighbor_counts` | 读 | device | int32[2·L] | 第 l 张表：（在 `neighbor_pairs` 里的起点，以对计；本次的对数） |

- create JSON 加键 `"neighbor_lists": [{"name": ..., "n_a": ..., "n_b": ..., "d_max": ...}]`。只加键，`molink_abi_module` 仍为 1。
- **实施时的改动（2026-11-10）**：原稿把起点和容量写在 create JSON 里，`neighbor_counts` 只有对数。但对表溢出扩容后各表起点会变，而 create JSON 是建 Context 时定死的，所以起点改为每次随 `neighbor_counts` 给出。模块从 `neighbor_pairs` 的绑定大小知道总容量（启动网格用），对数在设备上读。
- 原子组存在 `MOLINKForce` 里（runtime 要用来筛对），也写进 XML 序列化。

### 2.4 让表总是新的

- MOLINKForce 单独在一个 force group 时，`getState(groups=那一组)` 不会准备表（§1.2 第 4 条）。做法：插件在 kernel 初始化时，用 `addInteraction` 给自己所在的 force group 注册一个**源码为空**的 interaction，cutoff 取 `d_max`。初始化顺序赶得上（第 7 条）。
- 同组已有别的 nonbonded interaction 时，cutoff 必须与它相同（第 5 条）：这时不注册，直接沿用。
- `usesCutoff` / `usesPeriodic` 照 System 里 NonbondedForce 的设置填，保证全 context 一致。

### 2.5 溢出（照 OpenMM 自己的做法，§1.2 第 6 条）

- 对表容量初值取 min(n_a × n_b（A 组内部时为 n_a(n_a−1)/2），按块表容量估的上界)。
- 转换 kernel 计数时不越界写；计数异步下载到 pinned 内存并记事件。
- 用 `addPostComputation` 注册一个 post computation：在 `finishComputation` 里等这个事件（OpenMM 自己的邻居表也在同一位置同步一次），发现超了就扩容 1.2 倍并 `setForcesValid(false)`，OpenMM 会整次重算。

### 2.6 确定性

对表顺序每次可能不同（OpenMM 主表本身就是原子加分配位置，§1.2 第 9 条）。openmm-ES 的 strict 续跑要求逐位相同，他们说会在模块里二选一：排序后固定顺序求和，或定点原子加。建议定点原子加（与顺序无关，OpenMM 自己的力就是这么加的，第 10 条）；如果他们要排序，runtime 可以提供"按 (i, j) 排好序"的选项，代价是每次一次排序，要测。

### 2.7 不能用 OpenMM 表的情况

| 情况 | 处理 |
|---|---|
| NonbondedForce 不用 cutoff（真空） | create 报错：此体系没有 OpenMM 邻居表 |
| `d_max` > 表的 cutoff | create 报错 |
| CPU / Reference 平台（minimize 兜底，`ABI_MODULE_LOADER_DESIGN.md` §2.10） | 宿主中转路径在 host 上按 `d_max` 暴力建对表（只为兜底，不求快） |

不做自建 cell list。如果第 4 步显示转换比全部对硬算还慢，再回来考虑。

## 3. 实施步骤与验收

| 步 | 做什么 | 验收 | 机器 |
|---|---|---|---|
| 0 | 读 OpenMM 源码核对 | **已完成（2026-11-10）**：§1.2 | — |
| 1 | `MOLINKForce::addNeighborList`、create JSON、两个标准缓冲区、XML 序列化、SWIG | 序列化存读再存逐字相同。**已通过（2026-11-10）** | 181 |
| 2 | 转换 kernel + 空 interaction 注册 + 溢出 post computation（**已通过，2026-11-10**） | **对表与暴力枚举集合相同**（周期立方 / 三斜；若干步后、barostat 改盒后、`setPositions` 后、读 checkpoint 后、重排后）；单独 `getState(groups=MOLINK 组)` 前先挪坐标，对表跟着变；人为把容量设很小，触发溢出后结果仍正确 | 181 冒烟 |
| 3 | `abi_probe` 加一个带 taper 的对势（只用 `neighbor_pairs`） | 对照同一 probe 不用邻居表的全部对实现，能量与力在浮点求和误差内一致；三精度。**已通过（2026-11-10）：两边都用定点求和，结果逐位相同** | 181 冒烟 |
| 4 | openmm-ES 把 hydration 接到 `neighbor_pairs`（他们的模块，他们写） | 他们按自己的模板对拍；同卡计时：用表 vs 现在的全部对（基线 L = 25 +0.070、L = 256 +0.482 ms/步），并单独计转换的耗时 | 5090，先报计划表 |
| 5 | Q4/Q6（openmm-ES A6） | 同上 | 同上 |

## 4. 风险

- **内部接口**：块表格式与参数位置属于 OpenMM 实现细节（§1.2 第 8、11 条），换 OpenMM 版本可能要改转换 kernel。现在只对 `openmm_dev` 里的 8.5.2.dev（36a30cb）。只改插件一处，模块不受影响。
- **每步转换的代价**：要扫一遍全体系的块表；块标记能筛掉多少，取决于组的原子在重排后怎么分布。**2026-11-10 实测（2080 Ti，DHFR，B = 全部水氧）：转换约 0.077 ms/步、与 A 组大小无关，按块筛选几乎无效**；小 A 时比全部对硬算还慢（`experiments/2026-11-10_neighbor_perf/RESULTS.md`）。同日第二版（每步先按内部行序排组标记、一个 warp 一个块、warp 投票整块跳过、warp 内前缀和后一次原子加）：2080 Ti 0.022 ms/步、5090 0.015 ms/步；5090 上 A = 25 时仍比全部对慢，A = 64 起更快（同一 RESULTS 末节）。
- **注册空 interaction 的副作用**：它会让 OpenMM 在算 MOLINK 组时也准备表；MOLINK 和 nonbonded 同组或总一起算时没有额外开销，单独算 MOLINK 组时多一次建表检查。第 2 步计时时一并看。

## 未确认（Claude 推断）

- §2.2 每步转换的耗时、块标记的筛除比例：没测。
- §2.6 定点原子加没有额外开销：按 OpenMM 力累加的做法推断，没测。
- §2.5 容量初值的估法：第 2 步按实测调整。
