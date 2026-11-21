# M-B：一个 MOLINKForce 挂多个 abi 模块（2026-11-20；构建 181，测试 fulda RTX 5090）

设计稿 `docs/MULTI_MODULE_FORCE_DESIGN.md`（§3 设计、§4 验收、§5 第 1–4 步）。
用户 2026-11-20：对"可以开工写 M-B 的代码吗"答"写"；对"在 181 上只用 CPU 编译"选了"181 只用 CPU 编译"；对剩余事项答"做起来"。
今天 GPU 在 fulda 上用，与 openmm-ES 窗口共用（用户："fulda 今天下午你和molink 共用"，经 openmm-ES 窗口转述）。

## 0. 改了什么

改动前的源文件快照在 `src_before/`（不做 git 操作，对照改动用它）。

| 文件 | 改动 |
|---|---|
| `projects/openmm-kokkos/src/MOLINKForce.{h,cpp}` | 每个模块的数据收进私有结构体 `ModuleData`（模块 0 也是）；新增 `addModule(library, config)`、`getNumModules()`；参数、表、全局参数、邻居表的各方法最后加 `int module = 0`。不带模块下标时行为不变 |
| `src/MOLINKForceImpl.cpp` | 默认参数收集全部模块的全局参数；粒子数检查逐模块 |
| `src/backends/MolinkCudaBackend.h` | 新增 `MolinkModuleLayout`（每个模块在共享 params / tables / globals 里的偏移，模块 0 在最前）；`MolinkCudaBindings` 加 `layout`；`molinkModuleCreateJson(force, system, module = 0)` |
| `src/CudaCalcMOLINKForceKernel.{h,cpp}` | 参数、表、全局参数按布局把全部模块首尾拼接；模块 0 的块大小沿用原公式 |
| `src/backends/AbiToolSCuda.cpp` | 每个模块各自 dlopen、create、bind、enqueue；gather、box、cellOffsets、邻居表转换各做一次；只有一个模块时用原来的 `scatterKernel`；多个模块时用新的 `scatterMultiKernel`（每个模块的力各自截断成 2^32 定点，整数相加后一次原子加）；create 失败的报错带模块下标（只有一个模块时文字不变） |
| `src/backends/NeighborPairsCuda.{h,cpp}` | 收集全部模块的表，组相同（作为集合）的只转换一次，初始容量取各声明中的最大值；`neighbor_counts` 每个模块一段视图，由 finalize kernel 顺带写出（原来限 1 个 block、32 张表，现在按视图数启动） |
| `src/HostCalcMOLINKForceKernel.{h,cpp}` | CPU / Reference 宿主中转：每个模块一个 `HostModule`，坐标上传一次，各模块的力按模块顺序加进平台力数组 |
| `src/MOLINKForceProxy.cpp` | 多模块时写版本 2（追加 `<Modules>`）；只有一个模块时仍写版本 1，输出逐字不变；两个版本都能读 |
| `python/molinkforce.i` | SWIG：`addModule`、`getNumModules`，以及各方法的 `module` 参数 |
| `tests/test_multi_module_cuda.cpp`（新）、`cuda-plugin/CMakeLists.txt` | 验收测试（下文 §1）与它的构建目标 |

模块一侧（`abi.h`、create JSON 格式、标准缓冲区名）没有改。

## 1. 正确性（`runs/20261120T163052/`；构建 `build/mb-20261120T163052`）

脚本 `run_mb.sh build`（181，`make -j8`，6 分 40 秒）、`run_mb.sh test`（fulda），补跑 `run_followup.sh`，再加一次手动补跑 smoke（见下）。

### 1.1 新测试 `test_multi_module_cuda`：40 PASS，0 FAIL

同一个 Context 里，group 1 是一个 Force 挂 4 个模块，group 2 是 4 个分开的 Force，配置一一对应。4 个模块都是 `abi_probe`，同一个 `.so` 装了 8 次：

- 模块 0：约束项，全局参数 `s`；
- 模块 1：对势，邻居表 A×B，d = 0.6，全局参数 `sB`；
- 模块 2：对势，邻居表的组与模块 1 相同（去重成一张）、d = 0.5，全局参数也叫 `s`（与模块 0 同名，共用同一个 Context 参数）；
- 模块 3：约束项，加 1 维表 `w` 和第 5 个每粒子参数 g。

| 情形 | 结果 |
|---|---|
| CUDA single / mixed / double，三斜盒：初始、Langevin 300 步、`setParameter`（共用的 s 与 sB）、改表 + 改每粒子参数 + `updateParametersInContext`、读 checkpoint、再跑 200 步 | 每一处力都逐位相同，**能量差都是 0**（判据允许 4 个末位） |
| mixed，邻居表初始容量 16（触发溢出扩容；合并后的表取 max(16, 自动) = 16） | 同上 |
| CPU 平台宿主中转 | 力逐位相同、能量相同 |
| 报错 | 其他后端调 `addModule` 被拒；`addModule` 不给库路径被拒；模块下标越界被拒；模块 1 create 失败时报错里带 "module 1" |
| XML | 4 个模块：存、读、再存逐字相同，版本 2，各模块的字段都能读回；1 个模块：仍是版本 1，没有 `<Modules>` |

### 1.2 只有一个模块时的回归：新旧构建在 fulda 上各跑一遍，全文对比

旧构建是 `np-20261110T155946`。

| 测试 | 旧 | 新 | 全文对比 |
|---|---|---|---|
| `test_neighbor_pairs_cuda` | 84 / 0 | 84 / 0 | 逐字相同 |
| `test_abi_module_cuda` | 121 / 0 | 121 / 0 | 只差一行报错里的构建目录路径 |
| `test_molink_serialization_cuda` | 9 / 0 | 9 / 0 | 逐字相同 |
| `smoke_molinkforce.py`（`fix2_*`） | 11 / 0 | 11 / 0 | 只差一行模块路径 |

smoke 前两次没跑完是我脚本的问题：`run_mb.sh` 漏设 `MOLINK_ABI_PROBE_LIB`，`run_followup.sh` 漏设 `MOLINK_ABI_MODULE_LIB`，新旧构建都在同一处 KeyError。两个变量都设上后，手动补跑的结果是 `fix2_*`。

### 1.3 openmm-ES `tests/molink`（新构建，模块 0.8.7 默认路径）

- 183 项：175 passed、8 failed（25 分 29 秒）。8 个失败全在 `test_molink_cvgraph.py`（嵌套 combine 3 项、`test_create_errors` 5 项）。这些要 0.8.8，0.8.7 按设计会按名字拒绝。
- openmm-ES 窗口核对过：16:38 时 cvgraph 文件有 12 项，175 + 8 = 171 + 12，所以 cvgraph 以外的 171 项全部通过，和它们的基线（0.8.7，171 passed）一致。
- 用 `build_v12`（0.8.8：S6 + S2，openmm-ES 窗口指定）单独跑 `test_molink_cvgraph.py`：13 passed、1 failed。失败的 `test_s2_pair_share_bitwise` 是测试自己的问题：CV 名 `co_r0` 不合 `CVSpec` 的命名规则（`src/om_sampling/spec/cv.py:104` 报 ValueError），在建 spec 时就停了，没有上 GPU。已告诉 openmm-ES 窗口。

## 2. 性能冒烟（`perf_runs/20261120T171728/`，fulda 5090，17:20–17:21；openmm-ES 窗口这段时间没碰 fulda）

脚本 `mb_perf.py` 和 `run_perf_fulda.sh`，由第 0 步的 `kforce_perf.py` 改来，体系和配对计时方法相同（DHFR mixed，10 轮 × 2000 步，预热 500 步）。
模块都是 `abi_probe`，k = 0，没有对势；"带表"指每个模块都声明同一张邻居表（A = 64 个蛋白重原子，B = 7023 个水氧），但模块不用它。

每步比 base（0.1422 ms/步）多出的时间（µs，95% 区间宽度都在 ±0.2 µs 以内）：

| K | K 个 Force | 1 个 Force、K 个模块 | 带表：K 个 Force | 带表：1 个 Force、K 个模块 |
|---|---|---|---|---|
| 1 | 6.1 | 5.5 | 21.4 | 20.4 |
| 2 | 21.3 | 19.5 | 56.4 | 36.7 |
| 4 | 60.1 | 49.4 | 129.4 | 66.9 |
| 8 | 135.5 | 112.6 | 259.7 | 129.3 |

读法：
- **邻居表去重**：一个 Force 带表减去不带表，K = 1 / 2 / 4 / 8 分别是 14.9 / 17.2 / 17.5 / 16.7 µs，与 K 无关，只转换一次；分开的 Force 是每个各转换一次。所以 K = 8 时每步省 130 µs。
- **共用坐标读取和力写回**：K = 8 时一个 Force 比 8 个 Force 省 22.9 µs，即每多一个模块省约 3.3 µs，和 11-10 nsys 量到的 gather + scatter（3.1 + 1.3 µs）同量级。
- **每多一个模块仍要多约 15 µs**（一个 Force 时 (112.6 − 5.5) / 7 = 15.3 µs；分开时每多一个 Force 18.5 µs）。这部分 M-B 省不掉：模块自己的 kernel（`abi_probe` 的约束项对全部 N 个原子循环，k = 0 也照算）、bind / enqueue，以及每个模块写满 3N 力、scatter 再读 K 份 3N。哪一项占大头没拆【未测，要 nsys】。
- 计时前的逐位核对（`mb_perf.log` 的 check 行）在这里没有实际意义：k = 0、没有对势，两边的能量和力都是 0。正确性以 §1.1 为准。

## 结论

- M-B 按设计工作：多模块和分开挂多个 Force 力逐位相同（§1.1）；只有一个模块时输出不变，openmm-ES 回归一致（§1.2、§1.3）。
- 性能上收益最大的是邻居表去重（每多一张重复的表省约 16 µs/步）；共用坐标读取和力写回每个模块省约 3 µs/步。
- 每个模块剩下的约 15 µs/步主要来自"模块写满 3N 力 + scatter 读 K 份"这条约定和模块自身的 kernel。要再省，得改约定，比如允许模块只写自己碰到的原子。这超出了 M-B 的范围，没有做；要做先拆清楚开销。

## 3. 没做

- nsys 拆分：每个 Force 约 18 µs 的固定开销里，GPU 和 CPU 各占多少。
- 2080 Ti（今天避开 181 的 GPU）。
- openmm-ES 复杂负载在多模块下的计时（他们的 S1 已把墙和 MetaD 合成一个模块配置，用不到 `addModule`）。
