# MOLINK × openmm_kokkos 融合方案

> **状态：Claude 起草（2026-10-29）；用户 2026-10-29 审后说"加在一起MOLINKForce  因为未来 捏到一起"——方案采纳，插件名定为 `MOLINKForce`（§7 第 1 条已定）。**
> §4 的契约改动按 §3 排在 M5，到时单独给用户看；§7 第 2–4 条仍待用户决定。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md`（含 §5.2）、`docs/CONTRACT_v0.2.md` | MOLINK 设计稿与现行契约 |
| `projects/openmm-kokkos/OpenMM_Kokkos_Hybrid_Execution_Plan.md` | kokkos 设计稿：H1–H4、§2 架构、§3 context 风险、§4 P0–P5 |
| `projects/openmm-kokkos/CONSTRUCTION_PLAN.md` | kokkos 施工口径：§3.5 继承知识点（含 CPU offload 负结论）、§7 与设计稿的差异（OpenMM 改用 8.5.2.dev） |
| `projects/openmm-kokkos/docs/CHANGELOG.md` | kokkos 每张施工卡的结论，到 2026-10-28 |
| `projects/openmm-kokkos/docs/openmm_cuda_lifecycle.md` | OpenMM CUDA 的 context / stream / buffer 协议，接入 OpenMM 的依据 |
| `/home/ruigengji/openmm_kokkos/results/P1-4/CONCLUSIONS.md` | GPU 实测：两 context 开销、primary-context shim、PythonForce 开销与 NaN |
| `projects/README.md` | 合并目录是正式版本；原项目冻结并只读提供依赖前缀；默认依赖路径需显式覆盖 |

## 0. 用户原话（2026-10-29）

- "openmm_kokkos 最后是会被吸收到我们这里面了。。。 是吧 。。。 然后 大家 都可以捏到一起了"
- "openmm_kokkos 搬过去 剩下的暂时不管。。 那是未来计划 先把他俩 本质 俩性能调控设备融合"

## 1. 两边现状（已核实）

### 1.1 openmm_kokkos 已经做成、并在 GPU 上验过的

出处：`docs/CHANGELOG.md`、`results/P1-4/CONCLUSIONS.md`；机器 kasuga01（2080 Ti），OpenMM 8.5.2.dev-36a30cb，Kokkos 5.2.2。

| 项 | 结果 |
|---|---|
| OpenMM 插件栈 | `KokkosForce` / `KokkosForceImpl` / Reference + CUDA kernel；标准插件布局：API 库 `libOpenMMKokkos.so` + `plugins/libOpenMMKokkosCuda.so` |
| 零拷贝接 OpenMM buffer | 直接读 `posq`（mixed 时加 `posqCorrection`）、`atomIndex`，按 2^32 定点、SoA 三面原子加进 OpenMM 的 `long long` 力缓冲，能量加进 OpenMM `energyBuffer`。nsys：力路径每步 0 次 H2D/D2H |
| 正确性 | `test_kokkos_force_cuda` 83/83：single/mixed/double × 真空/三斜 PBC × 参数更新 / 500 步后；force group 混组、r-RESPA、checkpoint 回滚 |
| context 互操作（P0-3） | Kokkos 每次 launch 都把当前 context 换成设备 primary context；OpenMM 用的是自己 `cuCtxCreate_v2` 建的 context。两 context 之间用 event 双向桥接可以保序 |
| 两 context 的代价 | 每次力评估 GPU 空等约 216 µs（DHFR mixed，nsys），ala 体系 +152–167%，DHFR +32–34% |
| primary-context shim | `LD_PRELOAD` 劫持 `cuCtxCreate_v2` / `cuCtxDestroy_v2`，让 OpenMM 改用 primary context：开销降到 +0–2 µs（ala / DHFR），83/83 仍通过，原生 OpenMM 不受影响（差 <1%）。局限：同卡所有 OpenMM Context 与 Kokkos / JAX / Torch 共用一个 context；只作过渡，正式方案是改 OpenMM |
| PythonForce 实测 | 每步开销：NumPy +1.1–4.2 ms，JAX（GPU、jit、自动微分）+3.1–5.2 ms；water_9nm 上偶发 NaN，定位到 OpenMM PythonForce 工作线程路径 |
| CPU offload bonded | 前置项目实测 0.95–0.99×，无净收益（CONSTRUCTION_PLAN §3.5-8） |

### 1.2 MOLINK 现状

| 项 | 状态 | 出处 |
|---|---|---|
| OpenMM 插件 | 骨架，`computeForceAndEnergy` 固定返回 0 | `adapters/openmm_plugin/openmm/MOLINKForce.cpp` |
| Tool S CUDA 模块 | 只编译过；能量没归约、`wait` 没处理、释放了外部传入的 `energy_d` | `sdk/examples/tool_s/tool_s_cuda.cu`；`docs/ACCEPTANCE_2026-10-26.md` |
| 模块 C ABI | `abi.h` v0.1；CPU 版经 ctypes 验过（F1/F3 已修） | `sdk/include/molink/abi.h`；`docs/FIXES_2026-10-27.md` |
| 契约 | v0.2（三种 kind、时序、进程、资源、适配器） | `docs/CONTRACT_v0.2.md` |
| IR / legality / scheduler | Python 实现，单测通过（64 条，未在本次复跑） | `molink/`；`docs/FIXES_2026-10-27.md` |
| bench | M / A / A2 能跑（CPU Reference），B–E 未实现 | `bench/run.py` |

### 1.3 重叠与互补（逐层）

| 层 | openmm_kokkos | MOLINK | 谁更成熟 |
|---|---|---|---|
| 接入 OpenMM（插件、buffer、定点力、reorder、force group、checkpoint） | 已实现、GPU 验过 | 骨架 | **kokkos** |
| CUDA context / stream 统一 | 实测问题 + shim 方案 | 没有 | **kokkos** |
| 模块边界（谁能挂进来、怎么声明） | 只有 KokkosForce 一种 | `abi.h` + 契约 v0.2 | **MOLINK** |
| 任务 / 依赖描述 | 设计稿 §2.3 伪接口 `Task{backend, reads, writes, depends, stream, sync}`，计划在 P3 提取，未实现 | IR（Task / Edge / Buffer）+ legality + scheduler 已实现 | **MOLINK** |
| 算子后端 | Kokkos（Serial / OpenMP / CUDA） | native CUDA 示例（未完成） | kokkos |
| 正确性矩阵 | 精度 × PBC × 调用模式 × force group × 状态扰动，83 条 | CPU ctypes 对 oracle | **kokkos** |
| 基准 | C++ + Python 基准，ala / DHFR / water_9nm，2080 Ti 实测 | harness 有 A–E 槽位，只在 CPU 跑过 | 各有一半 |

## 2. 融合后的样子（建议）

一句话：**kokkos 提供"怎么接进 OpenMM 的设备层"，MOLINK 提供"模块怎么声明、怎么排"。** 两边正好是一上一下，不需要谁替代谁。

```text
                OpenMM System / Context / Integrator
                              |
        MOLINKForce 插件  ← 由 KokkosForce 插件栈推广而来
        （posq / atomIndex / 定点力 / energyBuffer / reorder / force group / checkpoint）
                              |
                  设备层 context 策略（shim → 将来改 OpenMM）
                              |
          模块分派（按契约 adapter 选后端，同一套 buffer 绑定）
        +-----------+------------------+--------------------+
        |           |                  |                    |
   Kokkos 算子   native C ABI 模块   编译好的 JAX         现成 OpenMM Force
   （现有）      （abi.h，Tool S）   （PJRT，将来）       （TorchForce 等，Opaque）
                              |
         MOLINK IR / legality / scheduler：描述这些任务的读写与依赖
         （先单 stream 顺序执行，同 kokkos 设计稿 §2.3）
```

## 3. 步骤（建议顺序，每步带验收）

| 步 | 做什么 | 验收 |
|---|---|---|
| **M0** | 只改文档：把 §1 的事实并入 MOLINK 设计稿与 TODO；把 kokkos 设计稿的 H1–H4、P0–P5 门与 MOLINK G0–G5 对齐成一张表 | 用户审过 |
| **M1** | 在 molink 内能构建 kokkos 插件快照（`KOKKOS_*_DIR` 指向原目录 `third_party/`），181 上复跑 `test_kokkos_force_cuda`（冒烟一次） | 83/83 与原项目结果一致 |
| **M2** | 把 `KokkosForce` 插件栈推广为 `MOLINKForce`：buffer 绑定、定点力、能量、reorder、force group 这部分抽成公共层；Kokkos restraint 作为第一个后端 | 原 83 条对拍全部照过；Kokkos 后端数值不变 |
| **M3** | Tool S 作为第二个后端：走 `abi.h`，接同一套 buffer 绑定；同时修掉 `tool_s_cuda.cu` 的三个已知问题 | 套用 kokkos 的三方对拍矩阵（Reference / 原生 CEF / MOLINKForce）；nsys 力路径 0 次拷贝 |
| **M4**（2026-11-02 已完成，§3.3） | MOLINK IR 描述插件内的任务（读写哪些 buffer、依赖谁），scheduler 出单 stream 计划，插件按计划执行 | 计划执行与手写顺序数值一致；调度器自身开销单独量出 |
| **M5** | 契约 v0.3 的设备层字段（见 §4），再考虑 JAX（PJRT）后端（2026-11-02 草案：`docs/CONTRACT_v0.3_DRAFT.md`，待用户审） | 另起方案 |

### 3.1 M2 设计（2026-10-29，Claude 起草）

**目标**：`KokkosForce` 插件栈里"接 OpenMM"的部分变成公共层 `MOLINKForce`；"算什么"变成按名字选的后端。Kokkos restraint 是第一个后端，数值路径不变。

| 部分 | 现在（KokkosForce） | M2 之后 |
|---|---|---|
| 用户 API | `KokkosForce`：`addParticle(Vec3 ref, double k)` | **`MOLINKForce(backend)`**：每粒子参数是一个 `vector<double>`，个数和含义由后端规定（`getBackendParameterNames`）；PBC 开关、`updateParametersInContext` 同前 |
| 兼容 | — | `KokkosForce` 保留为 `MOLINKForce("kokkos.restraint")` 的薄子类，`addParticle(Vec3, k)` 换成 `{k, x0, y0, z0}`。现有测试和基准源码基本不用改 |
| ForceImpl | `KokkosForceImpl` | `MOLINKForceImpl`（逻辑不变：force group 判断、参数更新） |
| kernel 名 | `CalcKokkosForce` | `CalcMOLINKForce` |
| CUDA 公共层 | `CudaCalcKokkosForceKernel` 里混着：context 保存/还原、event 双向桥接、Kokkos 生命周期、参数 `CudaArray`、box、restraint functor | `CudaCalcMOLINKForceKernel` 只留前五样；参数数组改成 `N × P`（P = 后端参数个数） |
| CUDA 后端 | （在 kernel 里） | 接口 `MolinkCudaBackend::launch(exec, bindings, includeForces, includeEnergy)`；`kokkos.restraint` 的 functor 原样搬进 `backends/` |
| Reference 公共层 / 后端 | `ReferenceCalcKokkosForceKernel` | 同样拆成公共层 + `MolinkReferenceBackend::compute(...)` |
| 库名 | `libOpenMMKokkos.so`、`plugins/libOpenMMKokkosCuda.so`、`libOpenMMKokkosRef.so` | `libOpenMMMOLINK.so`、`plugins/libOpenMMMOLINKCuda.so`、`libOpenMMMOLINKRef.so` |

- 测试源码只改字符串：kernel 名 `CalcKokkosForce` → `CalcMOLINKForce`，库名检查 `OpenMMKokkos*` → `OpenMMMOLINK*`，注册函数名。测试逻辑、对照组、容差一律不动。环境变量 `OPENMM_KOKKOS_PLUGIN_DIR` 和宏 `KOKKOS_PLUGIN_DIR` 这类测试管道名暂不改。
- 后端参数表（M2 只有一项）写在 `MOLINKForce.cpp` 里；将来改由契约 manifest 提供（M4 / M5）。
- `adapters/openmm_plugin/` 下原有的 `MOLINKForce` 骨架（固定返回 0）被本实现取代；2026-10-30 已停用构建/加载入口，历史 C++ 源码保留，见 §3.2。
- **2026-10-29 代码已改；2026-11-01 验收通过**（Reference 17/17 + plugin_load 3/3，CUDA 83/83，全文输出与改前逐字相同；`experiments/2026-10-30_M2_validation/RESULTS.md`）。文件清单见 `projects/openmm-kokkos/docs/CHANGELOG.md` 当日 M2 行。
- **验收（节点空闲后再跑）**：① Reference：`test_kokkos_force`、`test_plugin_load`，改前改后逐条一致；② CUDA：`test_kokkos_force_cuda` 83/83，与 M1 结果逐条一致。改前的 Reference 基线还没取（节点忙，2026-10-29 未跑）；原项目的旧结果 `openmm_kokkos/results/P1-4/test_kokkos_force_reference_kasuga01.txt` 可以作参照。

### 3.2 M2 验证准备补充（2026-10-30）

用户本次授权“你可以往下做一点”，据此补齐验证入口和旧骨架隔离。当前仍未编译、
未运行 M2 插件，沿用节点忙时不跑的限制；没有修改计算公式、后端接口、数值容差或默认 context 策略。

- 验证入口改用 `experiments/2026-10-30_M2_validation/run_m2.sh`，不带模式只显示帮助。
  节点空闲后先 `host` 再 `cuda`；每次创建独立结果和构建目录，不覆盖 M1。
- Reference 装载测试精确加载 CMake 指定的本次插件文件，不再依赖 cwd 下的 `./build`。
- **修正上面的基线假定**：实查冻结目录缺 `build-k01/host/test_plugin_load` 和
  `libOpenMMKokkosRef.so`。Reference 数值对照用已有历史日志；新插件加载协议单独验，
  未取得改前协议基线时不宣称“两项改前改后均一致”。
- `adapters/openmm_plugin` 的历史同名骨架已停止构建/加载；C++ 源码保留。
  正式 C++ 实现仍在 `projects/openmm-kokkos/`，Python Force 包装尚未实现。
- 离线检查范围及后续命令见该实验目录 README。离线日志解析测试不属于 M2 数值验收。

### 3.2 M3 设计（2026-11-01，Claude 起草；用户："做起来"）

**目标**：Tool S 的 C ABI 模块（`sdk/examples/tool_s/`，`abi.h`）挂到 `MOLINKForce` 下，作为第二个后端 `abi.tool_s`；顺带修掉 `tool_s_cuda.cu` 的已知问题。

| 部分 | 做法 |
|---|---|
| 用户 API | `MOLINKForce("abi.tool_s")`，每粒子参数 `(x0, y0, z0)`（k 由模块固定为 100，与 CPU 版和 `reference.py` 一致）；新增 `setModuleLibrary(path)` 指定模块 `.so` |
| 后端（CUDA） | `backends/AbiToolSCuda.cpp`：`dlopen` 模块（`RTLD_LOCAL`，CPU / CUDA 两个变体导出同名符号）→ `create` → `select_variant("native_cuda")`。每次力评估在 Kokkos stream 上：① gather：`posq`（+mixed 的 `posqCorrection`）按 `atomIndex` 排回 system 序，写进后端自有的 float[3N] 暂存；② `bind_buffers`（B1：每次都重绑）+ `enqueue`（同一条 stream）；③ scatter：模块输出的 float[3N] 力按 2^32 定点原子加进 OpenMM 力缓冲，double 能量加进 `energyBuffer` |
| ref_positions | 直接绑 `MOLINKForce` 参数数组（OpenMM `CudaArray`，N×3 double，system 序），不另拷 |
| 公共层改动 | 后端接口加 `initialize(force, system)`（默认空）；`MolinkCudaBindings` 加 `stream`；析构时先在 Kokkos 存活条件下销毁后端 |
| 周期体系 | **拒绝**（`initialize` 抛异常）。依据：OpenMM 维护 `posCellOffsets`（`ComputeContext.h:449`），周期体系里 `posq` 可能被平移整盒长；Tool S 用裸坐标（manifest `pbc: …supported_but_unused`），直接用会静默算错。正确处理放到以后。**2026-11-02 已改为支持，见 §3.4** |
| Reference 平台 | 不做 `abi.tool_s` 的 Reference 后端（三方对拍里的 Reference 是 CEF 真值，不需要它） |

`tool_s_cuda.cu` 的修改（对照 `docs/ACCEPTANCE_2026-10-26.md` 的三条 + CPU 版 F1/F3 的契约）：

1. 能量：每原子能量写进模块自有块缓冲，单 block 归约写进绑定的 `energy_s`（原来只写块缓冲，没归约）。
2. `wait` 事件：逐个 `cudaStreamWaitEvent`（原来没处理，只在 n_wait>0 时整条 stream 同步）；`signal` 不写（`abi.h`：由 runtime 记录）。
3. 所有权：`destroy` 只释放模块自己分配的块缓冲，不再 `cudaFree` 绑定进来的 `energy_d`；不再把 `ref_positions` 镜像进私有内存（原来用默认流 D2D 拷，和 enqueue 的 stream 无序），改为 enqueue 时直接读绑定的缓冲。
4. 照 CPU 版补齐：bind 两遍校验（名字、重复、DEVICE 位置、access、空指针、精确 nbytes、对齐），失败清空；enqueue 消费绑定（B1），未重绑再调用返回 `MOLINK_ERR_CONTRACT`。
5. 数据类型保持与 CPU 版一致：坐标 / 力 float[3N]，ref / 能量 double。**FP64 物理门明确不做**（用户 2026-11-01："问题是 md精度都是fp32为主 你fp64干嘛"；"你写道todo里然后明确不做"）：验收按实际使用精度对照同精度原生 OpenMM。
6. 编译架构加 sm_75（2080 Ti），cudart 共享链接 env 里的 12.9（与插件同一份）。

**状态（2026-11-01）**：已实现并验收。`test_tool_s_cuda` 41/41；M2 的 CUDA 83/83 与 Reference 17/17 + 3/3 回归无变化（`experiments/2026-11-01_M3_tool_s/RESULTS.md`）。double 档 Tool S 力误差约为原生 CEF 的 7 倍，靠 float 舍入上界通过——来自 Tool S 的 float 契约；FP64 已按用户决定明确不做（见上第 5 条）。

**验收**：新测试 `test_tool_s_cuda`，结构照 `test_kokkos_force_cuda`：single / mixed / double × 真空，初始 / `updateParametersInContext` / 500 步后，三方对拍（Reference CEF / CUDA CEF / CUDA `MOLINKForce("abi.tool_s")`），容差同一公式（坐标舍入按模块的 float 取 2^-24）；forces-only / energy-only 一致；force group 隔离；周期体系被拒。M2 的两组测试照跑不退化。nsys 逐步零拷贝检查不在这次范围内（2026-11-02 补做：力路径每步 0 次拷贝，`experiments/2026-11-02_tool_s_nsys/RESULTS.md`）。

### 3.3 M4 设计（2026-11-02，Claude 起草；用户："然后我们继续大规模施工"）

**目标**：插件内部的任务由 MOLINK IR 描述，MOLINK 调度器出单 stream 计划，插件照计划执行。验收照 §3 表：计划执行与手写顺序数值一致；调度器自身的开销单独测出来。

| 部分 | 做法 |
|---|---|
| 任务声明（唯一来源） | 写在 API 库的后端表里（`MOLINKForce.cpp`，和每粒子参数表放在一起）：`MOLINKForce::getBackendTasks(backend)` 返回 `MOLINKTask{id, kind, reads, writes}`，顺序就是手写顺序。buffer 名的前缀表示归属：`openmm/`（posq、posqCorrection、atomIndex、forces、energy）、`molink/params`（公共层的参数数组）、以后端名开头的（后端自有）。`kokkos.restraint`：1 个任务。`abi.tool_s`：`gather` → `module`（kind `external`，调用 C ABI 模块）→ `scatter` |
| 导出给 MOLINK | 新工具 `molink_backend_tasks <backend>`（只链接 API 库，不需要 GPU）把声明打印成 IR JSON（`Graph.to_json` 格式，ir_version 0.1）。只写任务和读写集，不写边 |
| 出计划 | 新 CLI `molink plan plugin <tasks.json> --out DIR`：legality（G1 buffer 存在、G2 多写者、G3 由读写集推出 RAW 边）→ `make_plan(n_streams=1)` → `validate_plan`；写 `graph.json`、`plan.json`、`order.txt`（每行一个任务 id），并打印 legality 和 make_plan 各自的耗时。插件任务不属于某个契约模块（`module = null`），不做 M 组的 manifest 检查 |
| 插件执行 | `MOLINKForce::setExecutionOrder(ids)`。建 Context 时由 `resolveExecutionOrder()` 解析成下标：必须是全部任务的一个排列，并且同一步内的 RAW 不能颠倒（某任务读的 buffer 不能由排在它后面的任务写），否则抛异常（ARCH §6.3 legality：只查声明）。CUDA 公共层的 `execute`：没设顺序时调用后端的 `launch()`（手写顺序，也就是 M3 路径），设了就依次调用 `launchTask(i)`。Reference kernel 只做合法性检查（Reference 后端都是单任务） |
| 后端接口 | `MolinkCudaBackend` 加 `launchTask(int task, …)`；Tool S 的 `launch()` 改成依次调用 `launchTask(0..2)`，kernel 本身不变 |

- 单 stream：插件的全部任务都在它自己的那条 Kokkos stream 上；多 stream 的计划由 CLI 拒绝（只调用 `n_streams=1`）。
- 现在的两个后端都没有可重排的余地（restraint 只有 1 个任务；Tool S 是一条链），所以计划顺序必然等于手写顺序。M4 交付的是这条通路本身（声明 → IR → 计划 → 执行），**不带来性能收益**，也不宣称有。
- **不做**：多 stream；跨 Force 的调度（每个 `MOLINKForce` 是一个独立的 OpenMM Force，要把多个后端排到一起，得让一个 Force 挂多个后端，以后再说）；后端表改由契约 manifest 提供（M5）。

**验收**（新测试 `test_m4_plan_cuda` + 运行脚本 `experiments/2026-11-02_M4_plan/run_m4.sh`）：

1. 数值：两个后端 × single / mixed / double × {初始，500 步后}，计划顺序和手写顺序下 group 1 的能量和力、以及 500 步后的坐标逐位相同。逐位相同是推得出来的：两条路径按同一顺序排队同一批 kernel；力是 2^32 定点整数原子加，和加的先后无关；开了 DeterministicForces。
2. 非法顺序在建 Context 时报错：未知 id、缺任务、重复、RAW 颠倒（两种）。
3. 开销：Python 端打印 legality / make_plan 的耗时；C++ 端用 mixed 精度，两条路径交替各跑 7 轮 × 2000 步，报每步时间的中位数和轮间极差。只报数，不设门槛。
4. 回归：M3 的 `test_tool_s_cuda`、`test_kokkos_force_cuda`、`test_kokkos_force`、`test_plugin_load` 和 M3 的输出全文对比。

**状态（2026-11-02）**：已实现，冒烟跑通（181，2080 Ti）。`test_m4_plan_cuda` 37/37：数值 30 条逐位相同，非法顺序 6 条都被拒；M3 四个测试与 M3 全文一致（`test_plugin_load` 只差构建路径行）。出计划耗时 legality 约 0.2 ms、make_plan 约 0.4 ms。每步时间计划 − 手写为 −0.35 µs（Tool S）和 +0.92 µs（restraint），比轮间极差大，原因没查（详见 `experiments/2026-11-02_M4_plan/RESULTS.md`）。

### 3.4 Tool S 周期体系（2026-11-02，用户："周期性边际条件没修  赶快修"）

**做法**：`abi.tool_s` 的 gather 还原 OpenMM 的整盒平移，给模块的坐标与 `getState(Positions)` 相同：`posq (+posqCorrection) − ox·a − oy·b − oz·c`，盒矢量取 `CudaContext::getPeriodicBoxVectors`，运算顺序同上游 `CommonUpdateStateDataKernel::getPositions`。模块不改（仍是裸坐标、float 契约）。

- `posCellOffsets` 只在宿主侧维护。上游 36a30cb 里它在 reorder、`setPositions`（清零）、barostat `restoreCoordinates`、`loadCheckpoint`、`resetAtomOrder` 五处变化，其中 `setPositions`（未触发 reorder 时）和 barostat 还原不通知 reorder listener。所以照上游 `CommonCalcConstantPotentialForceKernel` 的做法：每次力评估比对宿主副本，变了才上传（上传后 fence 一次，只在变化时发生）。只对周期体系做。
- 不做最小镜像：模块没有盒子参数。`MOLINKForce::setUsesPeriodicBoundaryConditions(true)` 对本后端报错。
- `kokkos.restraint` 不动：它的 periodic 开关是最小镜像（同 CEF 的 `periodicdistance`）；不开时读平移后的 `posq`，与 OpenMM 原生 CEF 的行为相同（OpenMM 文档 `CustomExternalForce.h` 写明周期体系里坐标可能被平移整盒长）。

**验收**：`test_tool_s_cuda` 新增 `runPeriodic`，single / mixed / double × 立方 / 三斜，检查点：初始、600 步后、`setPositions` 后、`loadCheckpoint` 后。真值 = Reference CEF 在被测 Context 报出的坐标上求值；判据 = float 舍入上界。同一 Context 另挂一个读 `posq` 的 CUDA CEF，证明平移确实发生。

**状态（2026-11-02）**：已实现，冒烟跑通。`test_tool_s_cuda` 113/113，非周期部分与 M4 逐字相同；`test_kokkos_force_cuda` 83/83、`test_m4_plan_cuda` 37/37 无回归。读 `posq` 的 CEF 与真值差 2.2e4–2.7e5 kJ/mol，Tool S 在判据内（力误差 ≤ 6.4e-5）。barostat 路径补测（`runBarostat`，mixed × 立方 / 三斜，1000 步每步对照）：全部在判据内，`test_tool_s_cuda` 121/121；但"拒绝且 offsets 非零"这一目标路径只出现 1 次 / 3 次（`experiments/2026-11-02_tool_s_pbc/RESULTS.md`）。

### 3.5 Tool S 移到 OpenMM 自己的 context 里执行（2026-11-02，用户："你先把你自己 性能 优化好"）

**依据（实测）**：`experiments/2026-11-02_tool_s_nsys`（DHFR mixed，2080 Ti，最后 400 步中位数）：Tool S 路径前后各有 108.0 / 106.9 µs GPU 空等（OpenMM context ↔ primary context 切换），Tool S 自身计算 32.7 µs；步长周期 812.1 → 1068.8 µs（+257）。即约 215 µs 是两个 context 的代价，不是计算。这与 openmm-torch 1.5.1 TorchForce 的固定开销是同一类原因（两个 context，`CudaTorchKernels.cpp` 153/176/184 行的 `cuCtxSynchronize`，已核对源码）。

**做法**：后端声明 `usesOpenMMContext()`。为 true 时公共层不桥接，在 OpenMM context 为当前 context（`ContextSelector`）时调用后端，`stream` = OpenMM 当前 stream；`initialize` 与析构也在 OpenMM context 里。`abi.tool_s` 改为这种后端：gather / scatter 由 Kokkos 改成普通 CUDA kernel（运算逐项不变），缓冲改为 OpenMM `CudaArray`，offsets 上传用 `CudaArray::upload`（同上游 `CommonCalcConstantPotentialForceKernel`）。Tool S 模块本身不改：它只用 CUDA runtime、不调 `cudaSetDevice`，跟随当前 context。

- `kokkos.restraint` 不变：Kokkos 每次 launch 都切到 primary context（P0-3 B3），离不开桥接；要去掉它的切换代价只能靠 shim 或改 OpenMM（§7 第 2、4 条，待用户定）。（后来在 §3.6 给 restraint 加了 native_cuda 变体，CUDA 上默认不桥接；Kokkos 变体仍然是这里说的情况。）
- 不改契约；`CONTRACT_v0.3_DRAFT.md` §2.2 的 `resources.gpu.context: primary | openmm` 正好对应这两种后端。

**验收**：`test_tool_s_cuda` 与上一次（周期体系 + barostat 那次）全文对比；`test_kokkos_force_cuda`、`test_m4_plan_cuda` 回归；DHFR mixed 每步时间 base / 改前 / 改后 / 原生 CEF 交替 5 轮；新路径的 nsys（context 数、gather 前 / scatter 后的空等）。脚本 `experiments/2026-11-02_tool_s_openmm_ctx/run_ctx.sh`。

**状态（2026-11-02）**：已实现并验收（181，2080 Ti）。三个测试全过，输出与上一次运行全文 0 行不同（逐位不变）。DHFR mixed 每步额外开销 +281.30 µs → **+5.50 µs**（原生 CEF +5.33，约束原子数不同，只比量级）；nsys：Tool S 4 个 kernel 全在 OpenMM context，前后无空等。`kokkos.restraint` 仍桥接（约 +230 µs）。`experiments/2026-11-02_tool_s_openmm_ctx/RESULTS.md`。（restraint 后来见 §3.6。）

### 3.6 kokkos.restraint 移到 OpenMM context：native_cuda 变体（2026-11-02，用户选"先修 Kokkos restraint"）

**用户原话（2026-11-02）**：对"改成 OpenMM context 里的普通 CUDA kernel，代价是失去 Kokkos 的可移植性"答 "这个 问题是  我们可以给移植版本 写移植版本的东西 （但是我没HIP"；"因为你在这里拷了 两边啊 （浪费时间了啊 同意吧"。

**做法**：同一个后端名可以有多个变体，按（后端名，变体）分派。`kokkos.restraint` 加 `native_cuda` 变体，作为 CUDA 平台默认：OpenMM context 里、OpenMM 当前 stream 上的普通 CUDA kernel（`src/backends/NativeRestraintCuda.cpp`），运算与 Kokkos functor 逐项相同，最小镜像直接复用 `kokkos/RestraintOps.h`。Kokkos 变体保留为可移植版本，`MOLINKForce::setVariant("kokkos")` 选用；Reference 只接受空或 `kokkos`。公共层只在有 Kokkos 后端时初始化 Kokkos：没有 Kokkos 后端时不建 primary context，也不建桥接 stream / event。`MolinkCudaBackend::launch` / `launchTask` 的 `exec` 改为指针，OpenMM context 后端传 nullptr。

- 不改契约。变体对应 `CONTRACT_v0.3_DRAFT.md` §2.2 的 `resources.gpu.context: openmm`（native_cuda）/ `primary`（kokkos）。

**验收**：两个变体的 `test_kokkos_force_cuda` 都与上一次运行全文对比；`test_tool_s_cuda`、`test_m4_plan_cuda`、Reference 两个测试回归；DHFR mixed 每步时间 base / 改前 / Kokkos 变体 / native / CEF / Tool S 交替 5 轮；nsys 看 context 数。脚本 `experiments/2026-11-02_restraint_openmm_ctx/run_rst.sh`。

**状态（2026-11-02）**：已实现并验收（181，2080 Ti）。六个测试全过，与上一次运行全文 0 行不同（两个变体逐位不变）。DHFR mixed 每步额外开销：改前 +256.87 µs → native_cuda **−4.36 µs**（在 base 自身约 4.6 µs 的极差以内，即与 base 分不开）；Kokkos 变体仍为 +255.80。小体系（`test_m4_plan_cuda`）227.56 → 16.25 µs/step。nsys：kernel 全在 OpenMM context，不再有 Kokkos 初始化的第二个 context。`experiments/2026-11-02_restraint_openmm_ctx/RESULTS.md`。HIP 等非 CUDA 平台只有 Kokkos 变体，没测过。

### 3.7 全局参数（2026-11-02，为 openmm-ES 路径 A 打地基）

**用户原话（2026-11-02）**：对"要我先给 MOLINKForce 补上 global parameter（setParameter 下一次算力生效）吗？"答 "是的  然后你告诉对面大概有什么需求 明确告诉对面增量"；验证用后端选 "restraint 加可选缩放 (Recommended)"。此前："我可以叫他做增量 啊 保持两条腿即兼容性"。

**做法**：后端表给每个后端声明全局槽（含义名 + 默认值，`MOLINKForce::getBackendGlobalSlots`）；`addGlobalParameter(name, default)` 依次把 Context 参数名绑到下一个槽，未绑定的槽取默认值。`MOLINKForceImpl::getDefaultParameters` 交出绑定的参数，`setParameter` / `getParameter` / checkpoint 都走 OpenMM 自己的机制。公共层（CUDA、Reference）每次 execute 现取 `context.getParameter`，按值经 bindings 传给后端、作为 kernel 参数：无设备缓冲、无上传、无 host 同步。`kokkos.restraint` 一个槽 `scale`（默认 1）：`k_i <= 0` 仍跳过，然后 `k *= scale`；不绑定时乘 1 精确，逐位不变。`abi.tool_s` 无槽。

- 不改契约，不改 `abi.h`：C ABI 模块拿不到全局参数，要给模块用须改 `abi.h`（契约改动，待用户说"加"）。

**验收**：新测试 `test_molink_globals_cuda`（两个 CUDA 变体）：槽 API；三方对拍（Reference CEF 带同名全局参数）在默认值、`setParameter` 后、λ=0；不绑定 vs λ=1 逐位相同；动力学中途改 λ，与"晚一步改"的对照比；checkpoint 恢复。回归与上一次运行全文对比。脚本 `experiments/2026-11-02_molink_globals/run_glb.sh`（冒烟）。

**状态（2026-11-02）**：冒烟通过（181，2080 Ti）。`test_molink_globals_cuda` 83/83；动力学中途改 λ：MOLINKForce 与 Reference 差 1.67e-9 nm（原生 CEF 1.94e-9），晚一步改的对照差 1.30e-3 nm，即下一次力评估生效。回归全部 0 行不同。未测：Reference 平台带全局参数、每步开销、OpenMM CUDA Graphs。`experiments/2026-11-02_molink_globals/RESULTS.md`。路径 B 的 bias 表未做。

### 3.8 C ABI 模块拿全局参数：运行时绑定 host 只读缓冲区（2026-11-02，设计，未实现）

**起因**：openmm-ES 一侧指出 `abi.h` 的 `enqueue` 只收缓冲区和流，没有参数槽，umbrella 的 κ、中心只能在建模块时写死；两条路：改 `abi.h`（契约改动），或运行时每次把参数值放进一个只读缓冲区。用户（2026-11-02）："这个 你 看你咋办"。

**决定（Claude，按用户授权）**：走第二条，**不改 `abi.h`**。依据（读 `sdk/include/molink/abi.h` 核对）：`molink_buffer_slot` 按名字绑定，已有 `MOLINK_OWNER_RUNTIME`、`MOLINK_ACCESS_READ`、`MOLINK_LOC_HOST`；规则 B1 要求每次 enqueue 前重绑、指针只在该次调用内有效。契约 v0.2 的 buffers 也已允许 `owner: runtime`（ARCH §5 例子里的 `neighbors`）。

**约定**：
- 模块 manifest 声明全局槽（顺序即绑定顺序），并声明一个缓冲区 `globals`：`{owner: runtime, access: read, location: host}`，`double[n]`，n = 槽数。
- MOLINKForce 的 C ABI 后端在每次力评估、`bind_buffers` 时加这一项，内容 = 本次力评估时 `context.getParameter` 的值（同 §3.7，未绑定的槽取默认值）。没有设备缓冲、没有上传。
- 模块在 `enqueue` 里读取这些值，**作为 kernel 参数按值传入**。不要用 `cudaMemcpyAsync` 从这块 host 内存往设备拷：它是 pageable 内存，CUDA 文档说这种拷贝开始前会先做一次 stream 同步。
- 模块若在内部捕获 CUDA Graph，参数值会被固定在捕获时；参数变了要重新捕获（ARCH §5.1"参数/权重更新时是否失效 CUDA Graph"）。
- 只适合少量标量（κ、中心这类）。路径 B 的 bias 表是另一回事，以后单独设计。

**用户决定（2026-11-02）**："cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"。即 CV 以 openmm-ES 提供的 `abi.h` 模块接入，molink 不写 CV 后端。由此 molink 要把 C ABI 后端从写死 Tool S（`src/backends/AbiToolSCuda.cpp:188-193`）改成按模块 manifest 通用装载（设计未写）。

**实现时机**：`abi.tool_s` 没有槽，没法拿它验证。等第一个有槽的 C ABI 模块（预计 openmm-ES 路径 A 的 φ/ψ umbrella）出来，再在 C ABI 后端里加这一项；验收用 openmm-ES 的对拍基准 `openmm-ES/experiments/2026-11-02_molink_parity_baseline/` 和 §3.7 的中途改参数测试。

### 3.9 实验：通用 C ABI 后端 `abi.module` 跑 openmm-ES 的 φ/ψ 模块（2026-11-02）

**用户原话（2026-11-02）**：对"要我写通用 C ABI 装载器的设计稿给你审吗？"答 "你实验一下"。

**做法（实验，不是定稿）**：`MOLINKForce("abi.module")` 与 `abi.tool_s` 同一实现（`src/backends/AbiToolSCuda.cpp`，构造参数区分），绑定通用缓冲区 `positions / forces / energy` 和 host 只读 `globals`（§3.8）；`setModuleManifest(JSON)` 原样交给 `molink_module_create`（模块配置，如二面角原子）；无每粒子参数；全局参数个数不限、由模块核对（后端表 `openGlobals`）。实验程序 `tests/exp_abi_module_cuda.cpp`，bench 变体 `ctf` / `abi_module`。

**结果**：回归 7 个测试与上一次全文 0 行不同。对照 Reference / CUDA `CustomTorsionForce`：single / mixed 下误差与原生同量级；double 下停在 float32 级（abi 坐标约定）；CV 原子外的力恰为 0。中途改参数：与原生差 1.13e-9 nm，晚一步改的对照 2.11e-3 nm。DHFR mixed 每步：模块 −5.06 µs、原生 CTF +1.55 µs，都在 base 噪声内。`experiments/2026-11-02_abi_module/RESULTS.md`。

**没定的（定稿设计时要答）**：缓冲区名与 manifest 键；模块用到的原子不进 IR 读写集；不认识的缓冲区忽略还是报错；全局参数个数由谁核对；TorchForce 没在同一次运行里对照。

**定稿设计（2026-11-03，用户："那么你先写 你的接口（ 然后再说测量的 事儿"）**：`docs/ABI_MODULE_LOADER_DESIGN.md`。Python 走 SWIG（用户定）。已实施、冒烟通过：`setModuleConfig` + create JSON、实例声明的每粒子参数、标准缓冲区表六项、SWIG 包装 `molinkforce`、验收模块 `sdk/examples/abi_probe`；`test_abi_module_cuda` 53/53，Python 冒烟 5/5（Python 与 C++ 的数逐字相同），回归 0 行不同（`experiments/2026-11-03_abi_module_loader/RESULTS.md`）。

## 4. 对契约的影响（需用户说"加"才改契约）

1. **`resources.gpu.context`**：模块用 OpenMM 自己的 context，还是 primary context（shim）。runtime 必须知道，因为 shim 会影响同卡上所有 OpenMM / Torch / JAX。
2. **`side_effects.force_accumulation`**：写进 OpenMM 力缓冲时，声明 2^32 定点 SoA 三面协议（kokkos 已核实）。
3. **适配器类型**：增加"进程内设备 kernel，直接读写 OpenMM buffer"（Kokkos、native CUDA、将来的 PJRT 都属于这一类）。
4. **契约 §4.4 的 JAX MLP 例子**：原先假设走 `PythonForce` 回调。kokkos 实测 PythonForce 每步多 1–5 ms，且工作线程路径会偶发 NaN，所以 `force_provider` 不建议走 `PythonForce`，改为编译后在进程内执行（openmm-jax 的 `JaxForce` / PJRT 形态）。

## 5. 不做（建议）

- CPU offload bonded：已有负结论（§1.1 最后一行）。
- FP64 物理门 / Tool S 改 FP64（用户 2026-11-01 决定不做，MD 以 fp32 为主；见 `docs/archive/docs/TODO.md`）。
- 完整 `KokkosPlatform`（kokkos 设计稿 §4-P5 路线 C）。
- 改 OpenMM 源码（kokkos 设计稿路线 B / MOLINK Tier 1）：要用户先定。
- HIP、多 GPU、5090 等其他卡：kokkos 也还没做。
- 不新增阈值；对拍容差沿用 kokkos 已有做法（以原生 CUDA vs Reference 的差异定 per-mode 容差）。

## 6. 两边关卡对照（M0 交付，2026-10-29）

把 kokkos 的假设 H1–H4 / 阶段 P0–P5 与 MOLINK 的 G0–G5（ARCH §11.5）放在一起。"现状"一列只写有证据的事实。

| kokkos | MOLINK 对应 | 关系 | 现状（出处） |
|---|---|---|---|
| H1 / P0：Kokkos 能否在 OpenMM context 里零拷贝共享 buffer（GO / CONDITIONAL / NO-GO） | 无直接对应；最接近 ADR-003（如何暴露 `CudaContext` 的 buffer / stream）、Tier 1 | MOLINK 缺这道门，融合后由 kokkos 的 P0 结论补上 | P0-3 实验在 kasuga01 做完：读写共享 PASS，context 被切（B3 FAIL）、包 OpenMM stream 无序（C1 FAIL）、event 桥接保序（X1/X2 PASS）。`P0_interop_report.md`（P0-4）**未写**；CHANGELOG 记"Claude 判断倾向 CONDITIONAL" |
| P1：最小插件正确 + 零拷贝 | **G1**：Tool S 经 ABI 在线算能量和力，物理测试通过 | 同一种门，对象不同（kokkos 是 restraint，MOLINK 是 Tool S） | kokkos：83/83 + nsys 0 拷贝（`results/P1-4/CONCLUSIONS.md`），`docs/P1_report.md` 未见。MOLINK：G1 未过（插件返回 0）。M3 交付 Tool S 的 G1 证据 |
| （无） | **G0**：≥2 个（体系 × MLP）组合中，≥15% 步耗时归因于模块边界 | — | kokkos 测到的边界开销是真实的 GPU 数据：两 context 每步约 216 µs（DHFR +32–34%）、PythonForce 每步 +1–5 ms。但负载是 restraint，不是 MLP，**按 G0 定义不算数**，只能作旁证 |
| （无） | **G2**：native MLP 完整 forward + force | — | 两边都没有 |
| H2 / P2–P3：融合 / 调度带来端到端净收益（超过重复噪声） | **G3**（D 优于 C）、**G4**（E 优于 D） | 同一类门：都要求端到端、对照原生 | 两边都未开始 |
| H3：CUDA 与 HIP 可移植 | 无 | MOLINK 没有可移植性目标 | 未开始 |
| H4 / P4：CPU / GPU 异构是否值得 | ARCH §6.5（异构反例）、§10.2 | 结论方向一致：GPU-only 是默认 | kokkos 继承的实测负结论：CPU offload bonded 0.95–0.99×（CONSTRUCTION_PLAN §3.5-8） |
| P5：插件 / OpenMM fork / 新 Platform 三条路线 | ARCH §8 Tier 0 / 1 / 2 | 一一对应：插件 ≈ Tier 0，fork ≈ Tier 1，新 Platform ≈ 超出 Tier 2 | 两边都停在 Tier 0（插件）；shim 是不改 OpenMM 的过渡 |
| （无） | **G5**：编译开销可摊销 | — | 未开始 |

## 7. 待用户决定

1. ~~融合后的插件名用 `MOLINKForce` 还是保留 `KokkosForce`。~~ **已定：`MOLINKForce`**（用户 2026-10-29："加在一起MOLINKForce  因为未来 捏到一起"）。
2. shim 是否作为 MOLINK runtime 的默认 context 策略（影响同卡所有框架）。
3. ~~正式版本：kokkos 后续开发是继续在原目录，还是从融合开始转到 molink 里。~~ **已定（用户 2026-10-29："我们最后 就只剩下 MOLINK 这个项目了"）：kokkos 部分从 M2 起只在 molink 里开发，原目录 `/home/ruigengji/openmm_kokkos` 冻结（不删，用户未要求删除）。**
4. 是否走"改 OpenMM 用 primary context"的正式方案（OpenMM fork / 补丁）。
