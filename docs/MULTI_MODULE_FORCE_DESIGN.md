# 一个 MOLINKForce 挂多个 abi 模块（M-B，含 M-C）设计稿

> **状态（2026-11-20）**：Claude 起草；用户说"写"之后已实施第 0–5 步。冒烟通过，见 `experiments/2026-11-20_mb_impl/RESULTS.md`：
> 多模块和分开挂多个 Force 力逐位相同；只有一个模块时新旧构建输出逐字相同；openmm-ES `tests/molink` 回归一致；
> 性能上邻居表去重每张省约 16 µs/步，共用坐标读取和力写回每个模块省约 3 µs/步。构建 `projects/openmm-kokkos/build/mb-20261120T163052`。
> 本稿推翻了 `docs/ABI_MODULE_LOADER_DESIGN.md` §2.1 的一条"不做"（多个模块共享一次 gather）。依据是第 0 步实测（§1），用户说"写"即同意。
> 来由 `docs/INDEX.md` §6.2 M-B / M-C。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §2–§5 | 接口、runtime 改动、验收 |
| `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3–§2.5、§2.9、§2.10 | 标准缓冲区表、create JSON、表、CPU / Reference 宿主中转；本稿对模块一侧原样沿用 |
| `projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp` | 现行单模块实现：gather → bind/enqueue → scatter |
| `docs/NEIGHBOR_LIST_DESIGN.md` §2.3 | 邻居表缓冲区格式；§3 去重要改的就是它 |

## 0. 用户原话

- 2026-11-20（对 openmm-ES 窗口说，经该窗口转述，原文记在 `openmm-ES/docs/design_cvgraph.md` §0.2）："你把他的分工全部丢过去"
- 2026-11-20（对本窗口）："这些 都是 叫你 的 工作 因为 对面 搭建的时候 遇到了问题"
- 2026-11-20（对 openmm-ES 窗口说，经转述）："对面 更急的就是这个啊"
- 2026-11-20（对"要我开始写 M-B 的设计稿吗？"）："做起来"

openmm-ES 的需求原文（`design_cvgraph.md` §0.3 M-B）：同一 Force 内多个模块共享坐标 gather 与力散射、共享邻居表；
模块之间先不需要互相读 CV 输出；验收"多模块与分开多个 Force 的能量 / 力在舍入内相同，确定性归约不变"。
触发：openmm-ES TODOLIST 1120-09～13 的新原语（空间 / 图 / 谱 / 场 / 冻结神经网络）会是独立 `.so`。

## 1. 为什么要做（依据）

现在每个 `.so` 要单独一个 `MOLINKForce`。每多一个 Force，每次力评估就重复下面这些（`AbiToolSCuda.cpp`）：

| 重复的工作 | 量（5090，DHFR 23,558 原子，mixed） | 出处 |
|---|---|---|
| gather（posq → system 序 float[3N]） | 3.1–3.3 µs GPU | openmm-ES `experiments/2026-11-10_molink_perf/RESULTS.md` v1 表 |
| scatter（float[3N] → 定点力缓冲） | 1.3 µs GPU | 同上 |
| 邻居表转换（每张表扫一遍 OpenMM 块表） | 每张表约 15 µs GPU | `docs/NEIGHBOR_LIST_DESIGN.md` §4 |
| 宿主侧 `syncCellOffsets` 逐原子比对（周期体系） | O(N) CPU，每个 Force 一遍 | `AbiToolSCuda.cpp` `syncCellOffsets` |
| 模块写满自己的 3N 力 | 3N float 写 | `ABI_MODULE_LOADER_DESIGN.md` §2.3 |

这些都是 GPU 时间。按 M-A 第 0 步（`experiments/2026-11-20_ma_launch_share/RESULTS.md`），这类体系上 GPU 是关键路径，
所以省下的 GPU 时间会直接变成每步墙钟。

估算（**Claude 推断，未测**）：5 个新原语模块各带 1 张邻居表时，分开 5 个 Force 约 5 × (4.4 + 15) ≈ 97 µs/步；
同一 Force 共享 gather 和 scatter、表去重后（假设 5 张表都相同）约 4.4 + 15 ≈ 19 µs/步，再加上 5 个模块自己的计算。
DHFR 无偏置基线 141 µs/步（同一 RESULTS）。所以 §5 第 0 步要先实测这笔账，再写代码（ARCH §13：先有瓶颈依据，再加抽象层）。

**第 0 步实测（2026-11-20，fulda 5090，DHFR mixed；`experiments/2026-11-20_mb_step0_kforce/RESULTS.md`）**：
每多挂一个 `abi_probe` Force，每步多 17–19 µs（第 1 个只多 6 µs）；每多一张重复的邻居表，每步多 15–17 µs；两者都随个数线性增长。
8 个 Force 各带同一张表：0.402 ms/步，基线 0.142。上面的估算基本成立，M-B 有依据。
18 µs 里 M-B 能省掉多少还没拆开：gather 和 scatter 的 GPU 时间只有约 4.4 µs，剩下的部分可能在 CPU 侧【未测】，§5 第 5 步用 nsys 拆。

## 2. 范围

- **做**：`abi.module` 后端一个 Force 挂 K ≥ 1 个模块；共享 gather、box、cellOffsets 同步、力和能量的 scatter；
  相同的邻居表只转换一次（M-C 由此覆盖）；CUDA 平台和 CPU / Reference 宿主中转都支持；XML 序列化、SWIG。
- **不做**：模块之间互读输出（openmm-ES 说先不需要）；跨 Force 共享邻居表（M-B 做了就不需要，openmm-ES 同意）；
  KERNELCRAFT 式融合（M-D）；CUDA Graph（M-A，第 0 步结论是不值得）；改 `abi.h`；改 create JSON 格式（`molink_abi_module` 仍为 1）。
- **不变**：K = 1（只用现有 API）的行为、输出逐位不变。openmm-ES 现有 `tests/molink`（0.8.7 默认路径 171 passed）不用改任何代码。

## 3. 设计

### 3.1 模块一侧：什么都不变

每个模块照旧收到**自己的** create JSON（§2.4 格式），里面只有它自己的 `globals` / `per_particle` / `tables` / `neighbor_lists` / `config`，
下标从 0 开始；照旧收到 §2.3 的标准缓冲区，`forces` 照旧由模块写满 3N 个数。
模块不知道同一个 Force 里还有别的模块。**所以现有 `.so` 不用改，openmm-ES 的新原语按现行约定写就行。**

### 3.2 `MOLINKForce` 接口（C++，SWIG 同名）

```cpp
MOLINKForce f("abi.module");
f.setModuleLibrary("libost_geom_bias.so");     // 现有：模块 0
f.setModuleConfig(cfg0);                       // 现有：模块 0
f.addGlobalParameter("kappa", 1.0);            // 现有：属于模块 0
int m1 = f.addModule("libspatial.so", cfg1);   // 新：返回模块下标（1, 2, …）
f.addGlobalParameter("lambda", 0.5, m1);       // 新的重载：最后一个参数是模块下标，缺省 0
f.addTable("bias", {64, 64}, m1);              // 同上
f.addNeighborList("hyd", groupA, groupB, 0.6, m1);   // 同上
f.addPerParticleParameter("w", m1);            // 同上
int getNumModules() const;
const std::string& getModuleLibrary(int module = 0) const;   // 现有的不带参数版本 = 模块 0
```

- 现有方法不带模块下标时一律作用于模块 0，K = 1 时与今天完全相同。
- 全局参数按 OpenMM 惯例：两个模块用同一个名字，就是同一个 Context 参数，各自的 `globals` 槽里都有它。
- 表、每粒子参数、邻居表的下标在每个模块内各自从 0 开始（与模块收到的 create JSON 一致）。
  `setTableValues(index, values, module = 0)`、`getNumTables(module = 0)` 等同理加模块下标。
- `updateParametersInContext` 上传全部模块的每粒子参数和表。建 Context 之后不能增减模块（同"不能加表"）。

### 3.3 runtime（CUDA 平台）每次力评估

在 OpenMM 当前 stream 上，按顺序：

1. **gather 一次**：同现行 gather，写进一块共享的 float[3N]，所有模块的 `positions` 都绑它（读）。
   cellOffsets 同步、`box` 每次力评估各做一次，不再每个模块一次。
2. **邻居表转换一次**：对整个 Force 去重后的表做转换（§3.4）。
3. **按模块下标顺序** bind + enqueue 每个模块。每个模块有自己的 `forces`（float[3N]）、`energy`（double[1]）、
   `particle_params`、`tables`、`neighbor_counts` 视图；`globals` 是它自己那几个槽的当前值。
4. **scatter 一次**：一个 kernel 读 K 块力缓冲，按模块下标顺序把每个模块的力分量各自截断成 2^32 定点整数（与现行 scatter 的写法相同），
   整数相加后对每个分量做一次 `atomicAdd`。整数加法满足结合律，所以**力缓冲的最终值和 K 个分开的 Force 逐位相同**。
   能量：第 0 行的线程按模块下标顺序把 K 个能量各加一次进 `energyBuffer[0]`（与分开 Force 时进同一个元素，只是相对 OpenMM 其他贡献的先后不同，最多差末位）。

显存：每多一个模块多 3N float 力缓冲 + 1 个 double；gather 的坐标缓冲只有一份。

### 3.4 邻居表去重（M-C）

- 两张表的 groupA、groupB 作为集合相同（A、B 对调不算相同，因为 `neighbor_pairs` 里 A 组在前），就合成一张：
  转换一次，d_max 取两者中大的。表本来就是超集（`NEIGHBOR_LIST_DESIGN.md` §2.3："模块自己按 dMax 查距离"），所以 d_max 取大不改变任何模块的结果。
  d_max 仍须 ≤ NonbondedForce 的 cutoff（建 Context 时照旧查）。
- `neighbor_pairs` 整个 Force 一块，所有模块都绑它。`neighbor_counts` 现在是"第 l 张表的（起点，对数）"，
  按模块给一份视图：模块 m 的第 l 张表 → 去重后的第 map[m][l] 张。视图由现有的计数 kernel 顺带写出（它本来就逐表写 counts），不新增 kernel。
- 模块 create JSON 里的 `neighbor_lists` 写它自己声明的 d_max（不是合并后的）。
- 溢出扩容、`setForcesValid(false)` 整次重算的机制不变（只是现在是整个 Force 一起）。

### 3.5 CPU / Reference 宿主中转（`HostCalcMOLINKForceKernel`）

同样的顺序：坐标转 float 拷到 GPU 一次、K 个模块依次 enqueue、力和能量拷回后按模块下标顺序加进平台力数组。
只为 minimize 兜底和验证（`ABI_MODULE_LOADER_DESIGN.md` §2.10），不求快。

### 3.6 序列化与 SWIG

- XML：`version` 1 → 2；新增 `<Modules>` 节，每个模块存库路径、config、自己的全局参数 / 每粒子参数 / 表 / 邻居表。
  读 version 1 照旧（全部归模块 0）。K = 1 时照旧写 version 1，所以现有 XML 产物逐字不变。
- SWIG：`molinkforce.i` 加新方法和带模块下标的重载。

## 4. 验收

| # | 内容 | 判据 | 机器 |
|---|---|---|---|
| A1 | 回归：K = 1 | `test_abi_module_cuda`、`test_neighbor_pairs_cuda`、`test_molink_serialization_cuda` 等现有测试全过，输出逐位不变；openmm-ES `tests/molink` 全套 171 passed（他们指定构建目录跑，不改代码） | 181 |
| A2 | 一个 Force 挂 K 个模块 vs K 个 Force（`abi_probe` 不同配置，K = 2、4；真空 / 周期；single / mixed / double） | 力缓冲逐位相同（§3.3 第 4 条的结论）；能量差 ≤ K 个末位（float 或 double，按精度）；同一输入重复算逐位相同 | 181 |
| A2' | 真实模块（2026-11-22 补）：KERNELCRAFT 模块 + openmm-ES ost_geom_bias 挂同一个 Force vs 各挂一个 Force | 同 A2。**冒烟通过**（180，mixed / double，力逐位相同、能量差 0）`experiments/2026-11-22_mb_real_multimodule/RESULTS.md` | 180 |
| A3 | 模块隔离 | 每个模块收到的 create JSON 只含自己的 globals / tables / 邻居表，下标从 0；两个模块同名全局参数 `setParameter` 后都生效（下一次力评估） | 181 |
| A4 | 邻居表去重 | 两个模块声明相同组：转换 kernel 每步只发一次（nsys 计数）；各自 d_max 截断后结果与分开时逐位相同；溢出扩容路径照旧 | 181 |
| A5 | 中途改参数 / 改表 | 动力学中途改某个模块的全局参数和表，下一次力评估生效（沿用现有"晚一步"对照） | 181 |
| A6 | CPU / Reference、minimize、XML 存读再存、SWIG | 三平台对照通过；minimize 兜底能跑；XML 逐字往返；Python 建多模块 Force 与 C++ 一致 | 181 |
| A7 | 性能 | 一个 Force K 模块 vs K 个 Force，K = 1 / 2 / 4 / 8，带 / 不带邻居表：每步墙钟与 kernel 个数；DHFR，配对计时 | 冒烟 181；结论只在 5090，先报计划表 |

## 5. 施工步骤

| 步 | 内容 | 产出 |
|---|---|---|
| 0 | **先测依据**：现有代码不改，DHFR 上挂 K = 1 / 2 / 4 / 8 个 `abi_probe` Force（各带 / 不带 1 张相同邻居表），量每多一个 Force 的每步开销 | **已做（2026-11-20，fulda）**：每个 Force 约 18 µs/步，每张重复的表约 16 µs/步，见 §1 |
| 1 | `MOLINKForce` 模块列表、带模块下标的重载、create JSON 按模块拼 | A3 的 JSON 部分 — **已做** |
| 2 | CUDA 后端：共享 gather / box / cellOffsets，逐模块 bind + enqueue，K 路 scatter | A1、A2、A5 — **已做，通过** |
| 3 | 邻居表去重 + 每模块 counts 视图 | A4 — **已做，通过**（去重由计时确认：一个 Force 不论 K 多少只多一次转换；没用 nsys 数 kernel 个数） |
| 4 | 宿主中转、XML version 2、SWIG | A6 — **已做，通过** |
| 5 | 性能（A7）：先 181 冒烟测单步耗时，再给 5090 计划表 | **冒烟已做（fulda）**：见 RESULTS §2；nsys 拆分没做 |
| 6 | 把接口发给 openmm-ES 窗口；他们的新原语按 §3.1 写，挂进同一个 Force | **已发（2026-11-20）** |

第 1–4 步都是冒烟规模（2080 Ti，几分钟）。

## 6. 风险

- **ABI 内存布局**：多模块后每个模块的 `particle_params` / `tables` 分开存，`updateParametersInContext` 的上传次数从 1 变 K（每粒子参数 + 表各一次）。只在段边界发生，不在热路径。
- **一个模块报错，整个 Force 都停**：现在分开 Force 时也是整个 Context 停，行为一样。报错信息要带模块下标和库路径。
- **dlopen 同一个 `.so` 两次**：两个模块用同一个库（例如两份 `ost_geom_bias` 配置）时，`dlopen` 返回同一个句柄，进程级全局状态会共享。
  openmm-ES 窗口 2026-11-20 只读核查了 `ost_geom_bias.cu` 0.8.7（本窗口没复查）：配置和设备 scratch 都挂在 create 返回的 State 上（:2986–3093，destroy 时 :3499 / :3519 释放），
  没有 `__device__` / `__constant__` / `__managed__` 全局数组，也没有函数内 static；唯一的进程级状态是 `thread_local g_create_error`（:2049），每次 create 开头清空（:3481）。
  所以 runtime 依次 create 多个模块时，**每个 create 失败后要立刻读 `molink_module_create_error()`**（现行装载器就是这样做的，多模块时保持）。A3 仍加"同库两实例"的用例。

## 7. 待用户决定

1. 推翻 `ABI_MODULE_LOADER_DESIGN.md` §2.1 的"不做：多个模块共享一次 gather"，按本稿做，前提是第 0 步实测有收益。
2. 本稿可以照做吗（说"可以开工"后从第 0 步开始）？

## 未确认（Claude 推断）

- §1 的 97 µs → 19 µs 估算：用的是不同实验的单项数字相加，没测过多个 Force 同时挂时的实际开销；邻居表转换每张 15 µs 是 `NEIGHBOR_LIST_DESIGN.md` §4 的单表数字，按表线性增加是推断（`NeighborPairsCuda.cpp:322` 起逐表发射）。
- 能量只差末位：按浮点加法顺序推断，没测。
- openmm-ES 新原语会各自带邻居表、组相同：按 openmm-ES 的描述推断，实际组可能不同，去重收益会更小。
