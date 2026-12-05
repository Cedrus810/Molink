# 通用 C ABI 装载器设计（`MOLINKForce("abi.module")` 定稿草案）

> **状态：Claude 起草（2026-11-03）。用户定了 Python 走 A（SWIG）并让实施（"A：SWIG 包装 做……"；"所以 应该没问题"）。§4 步 1–4 已实现、冒烟通过（`experiments/2026-11-03_abi_module_loader/RESULTS.md`）；步 5 由 openmm-ES 做。契约与 `abi.h` 未改（§5、§6 第 3 条仍待用户）。**
> 前身是实验后端（`docs/MERGE_KOKKOS_PLAN.md` §3.9，`experiments/2026-11-02_abi_module/RESULTS.md`）。本设计回答 §3.9 末尾"没定的"几条，并把 openmm-ES 暂定的外层（`openmm-ES/experiments/2026-11-02_molink_abi_torsion/`）对齐到一个固定接口。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §4.3、§5、§5.1、§7.3、§13 | 模块契约、副作用声明、内存所有权；§13"不要先写一堆没有瓶颈依据的抽象层" |
| `docs/CONTRACT_v0.2.md` §3.1、§3.7 | `native_c_abi` 适配器；v0.1 字段保留 |
| `docs/CONTRACT_v0.3_DRAFT.md` §2.1–§2.4 | `adapter.type`、`force_accumulation`、`physics.coordinates`（本设计用到其中的取值，但不依赖它并入） |
| `docs/CONTRACT_v0.3_ES_DRAFT.md` §4 G1 | "模块"与"作业配置"没分开；本设计对 C ABI 模块给出一个答案 |
| `docs/MERGE_KOKKOS_PLAN.md` §3.5、§3.7–§3.9 | OpenMM context 内执行、全局参数、host `globals` 约定、实验结果 |
| `sdk/include/molink/abi.h` | 本设计不改它 |
| `projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp` | 现有实现（Tool S 与实验 `abi.module` 共用） |
| `openmm-ES/experiments/2026-11-02_molink_abi_torsion/ost_torsion_abi.cu`、`manifest.yaml` | 第一个用户；§3 列出它要改的地方 |

## 0. 用户原话

- 2026-11-02："cv 应该丢给 openmm-ES 因为 molink 是 各种乱七八糟 玩意儿的  基础底座"
- 2026-11-02（对"C ABI 模块怎么拿全局参数"）："这个 你 看你咋办"
- 2026-11-02（对"要我写通用 C ABI 装载器的设计稿给你审吗？"）："你实验一下"
- 2026-11-03（对"是继续做各种接口吗？……要我先写第 1 步的设计稿吗？"）："那么你先写 你的接口（ 然后再说测量的 事儿"

## 1. 已核实的事实

| 事实 | 出处 |
|---|---|
| `abi.h` 的缓冲区按名字绑定，有 `MOLINK_OWNER_RUNTIME`、`MOLINK_LOC_HOST`；规则 B1：每次 enqueue 前重绑，指针只在该次调用内有效；`molink_manifest_desc.manifest_json` 是 create 时交给模块的 JSON 文本 | `sdk/include/molink/abi.h` |
| 实验后端 `abi.module` 已跑通 openmm-ES 的 φ/ψ 模块：与 `CustomTorsionForce` 误差同量级，中途改参数下一次力评估生效，DHFR mixed 每步开销在噪声内 | `experiments/2026-11-02_abi_module/RESULTS.md` |
| 实验后端现在：无每粒子参数；绑定 positions / forces / energy（+ globals）；把 `setModuleManifest` 的 JSON 原样交给 create；C++ 插件不解析任何 JSON | `AbiToolSCuda.cpp`（`generic` 分支） |
| openmm-ES 模块现在：create 读顶层键 `torsions`、`globals`；原子编号越界只能在 bind 时查（create 时不知道 N）；不认识的缓冲区名一律忽略 | `ost_torsion_abi.cu` 文件头与 `parse_config` |
| Tool S 模块：认识 positions / ref_positions / forces_s / energy_s，`box`、`neighbors` 接受但不用 | `sdk/examples/tool_s/tool_s_cuda.cu:163`–`:171` |
| openmm-ES 是 Python 代码；`MOLINKForce` 现在没有 Python 包装 | `docs/MERGE_KOKKOS_PLAN.md` §3.2（"Python Force 包装尚未实现"） |
| `openmm_dev` 里有 `swig`（`bin/swig`、`bin/swig4.0`）；OpenMM Python 的 `XmlSerializer.deserialize` 遇到 `<Force` 走 `_deserializeForce`，返回 `Force` | `ls`；`openmm/openmm.py:22147`、`:22217` |

## 2. 设计

### 2.1 范围

- **做**：`force_provider` + `same_step` + `in_process` + `native_c_abi` 的模块（v0.1 / v0.2 已有的组合），在 CUDA 平台、OpenMM 自己的 context 里执行。openmm-ES 的 CV + 谐和 umbrella 属于这一类。
- **不做**：`periodic_update` 的段循环、Sidecar、表格（路径 B）、多 walker；CPU / Reference 平台的 C ABI 后端；多个模块共享一次 gather（实验里每步开销已在噪声内，没有依据）；`cv_values` 这类模块额外输出由 runtime 读回（openmm-ES 的读数按 E4 在宿主用 float64 重算，不用它）。

### 2.2 三样东西分开

| 东西 | 谁写 | 什么时候定 | 内容 | 例子（φ/ψ） |
|---|---|---|---|---|
| **manifest** | 模块作者，随 `.so` 发布 | 构建时 | 模块能做什么：物理语义、用到哪些标准缓冲区、副作用（ARCH §5.1） | `manifest.yaml` |
| **实例配置** | 使用者（openmm-ES 的作业） | 建 Force 时 | 这一份 Force 具体算什么：原子、CV 列表 | `{"torsions": [[1260,1262,1264,1275], …]}` |
| **绑定** | runtime | 每次力评估 | 缓冲区指针与当前参数值 | positions / forces / energy / globals |

- 这就是 `CONTRACT_v0.3_ES_DRAFT.md` G1 对 C ABI 模块的答案：manifest 描述能力，实例配置每个 Force 一份，经 create 交给模块。
- **C++ 插件不解析 manifest，也不解析实例配置。** 绑定哪些缓冲区完全由 `MOLINKForce` 实例决定（§2.3）；manifest 的静态检查在 Python 侧（`molink/manifest.py`）做。理由：插件里不用引入 JSON 解析器；实验已证明这样够用。

### 2.3 标准缓冲区表（runtime 只发这些名字）

| 名字 | 方向 | 位置 | 类型 / 形状 | 语义 | 什么时候绑定 |
|---|---|---|---|---|---|
| `positions` | 读 | device | float32[N·3] | system 序；周期体系为未折回坐标（= `getState(Positions)`，`physics.coordinates: unwrapped`） | 总是 |
| `forces` | 写 | device | float32[N·3] | system 序，kJ/mol/nm；**模块每次 enqueue 必须写满全部 3N 个数**（不用的写 0），runtime 不清零 | 总是 |
| `energy` | 写 | device | float64[1] | kJ/mol，模块每次写入（覆盖） | 总是 |
| `globals` | 读 | host | float64[G] | 本次力评估时绑定的 Context 参数值，顺序 = `addGlobalParameter` 的顺序；**作为 kernel 参数按值传入**，不要从它往设备拷（§3.8） | G > 0 |
| `particle_params` | 读 | device | float64[N·P] | 每粒子参数，system 序，行优先；表外粒子为 0 | P > 0 |
| `box` | 读 | host | float64[9] | 当前盒矢量 a, b, c（行），nm；给需要跨分子最小镜像的 CV 用（坐标是未折回的） | System 是周期体系 |
| `tables` | 读 | device | float64[T] | 全部表首尾相接，布局见 create JSON 的 `"tables"`（§2.9） | 有表 |

- 精度：坐标与力是 float32，是 `abi.h` 现有约定（同 Tool S；FP64 用户 2026-11-01 已决定不做）。Context 是 double 精度时，runtime 在 gather 时转 float32。
- **模块端规则**：自己需要的缓冲区必须都在，缺了就报 `MOLINK_ERR_INVALID_ARG`；表里其他名字（模块不用的）忽略；表外的名字 runtime 不会发。这样 runtime 按实例绑定、模块按需取用，两边都不需要对方的 manifest。
- 和现状的差别：Tool S 的 `ref_positions / forces_s / energy_s` 对应 `particle_params / forces / energy`；openmm-ES 的 `cv_values` 不在表里（§2.1 不做）。

### 2.4 create 时交给模块的 JSON（`manifest_json` 的内容）

`abi.h` 不改，只规定 `manifest_json` 里放什么。runtime 在建 Context 时拼成：

```json
{
  "molink_abi_module": 1,
  "n_atoms": 23558,
  "periodic": true,
  "globals": ["kappa_phi", "kappa_psi", "at_phi", "at_psi"],
  "per_particle": [],
  "config": { "torsions": [[1260, 1262, 1264, 1275], [1262, 1264, 1275, 1277]] }
}
```

| 键 | 来源 | 用途 |
|---|---|---|
| `molink_abi_module` | runtime 常量 | 这份 JSON 格式的版本号；格式变了就加 1（不用 hash） |
| `n_atoms`、`periodic` | System | 模块在 **create 时**就能查原子编号越界（解决 openmm-ES 现在只能在 bind 时查的问题） |
| `globals` | `addGlobalParameter` 的名字，按顺序 | 模块核对个数与含义（如 φ/ψ 要 2·n_cv 个） |
| `per_particle` | `addPerParticleParameter` 的名字，按顺序 | 同上 |
| `config` | `setModuleConfig(json)` 原样嵌入 | 实例配置；runtime 不解析，必须是合法 JSON 对象，否则由模块报错 |

### 2.5 `MOLINKForce` 的 C++ 接口（`abi.module`）

```cpp
MOLINKForce f("abi.module");
f.setModuleLibrary("/path/libost_torsion_umbrella.so");
f.setModuleConfig(R"({"torsions": [[1260,1262,1264,1275],[1262,1264,1275,1277]]})");
f.addGlobalParameter("kappa_phi", 200.0);   // 已有（§3.7）；abi.module 个数不限
f.addPerParticleParameter("x0");             // 新：abi.module 专用；其他后端的每粒子参数仍由后端表规定
f.addParticle({...});                        // 已有
```

- `setModuleManifest` 改名 `setModuleConfig`（它装的是实例配置，不是 manifest）。
- 报错时机：建 Context 时（`initialize`）。runtime 自己报的只有"做不下去"的情况：库打不开、缺符号、`create` 失败。个数、原子、配置对不对由模块在 create 里查，runtime 不重复查。
- **更正（2026-11-03，openmm-ES 指出）**：上一版写"`create` 失败时附模块的 `last_error`"做不到——`molink_module_last_error` 要模块句柄，`create` 失败就没有句柄。现在装载器只报 "molink_module_create failed for <path>"。openmm-ES 的模块另导出了 `ost_torsion_create_error()`（线程局部变量）应急。
- **约定（用户 2026-11-03："加一个嘛"）**：模块可以另导出可选符号 `const char* molink_module_create_error(void)`，返回本线程上次 `create` 失败的原因，没有就返回 NULL。装载器在 `create` 失败时 `dlsym` 它，找得到就把原因附在报错后面（"molink_module_create failed for <path>: <原因>"），找不到就照旧。`abi.h` 不改，已有模块（Tool S）不用改。

### 2.6 Python 侧怎么用（openmm-ES 是 Python）

两条路，建议先 B、需要时再做 A：

| | A：SWIG 包装 | B：XML 反序列化 |
|---|---|---|
| 做法 | 照 openmm-torch 写 `.i`，生成 `molink.MOLINKForce` Python 类 | 插件注册 `MOLINKForce` 的 SerializationProxy；Python 写一段 XML，`XmlSerializer.deserialize` 得到 `Force`，`system.addForce` |
| Python 能做什么 | 全部方法 | 只能 `addForce`；参数一律走 `context.setParameter`（全局参数正是这样用的） |
| 代价 | 要构建 Python 扩展（`openmm_dev` 有 swig，不改环境；产物放项目目录、走 `PYTHONPATH`） | 只加一个 C++ 序列化类，没有 Python 扩展；顺带让 `MOLINKForce` 能存进 System XML |
| 风险 | 构建配置量大 | 返回的 Python 对象是基类 `Force`，拿不到 `updateParametersInContext`（路径 A 不需要） |

**用户决定（2026-11-03）：走 A。** 原话："A：SWIG 包装 做但是我怕慢。。。"；对"SWIG 只在建 Force / 调设置函数时经过，每步算力不经过它；OpenMM 与 openmm-torch 本身都是 SWIG 包装（已核对两份 `.py` 文件头）"答："是 这样的 torch 是因为反复 反复 cpu-gpu 传来传去  （ 闹心 ）所以 应该没问题"。XML 序列化（B 的那一半）作为 A 的补充，2026-11-03 已做（`src/MOLINKForceProxy.cpp`，`test_molink_serialization_cuda` 9/9；用户："走起"）。

### 2.7 时序与性能约定（沿用已验证的做法）

- 模块只在 runtime 给的 stream 上排工作，不同步 host，不调 `cudaSetDevice`（跟随 OpenMM context，§3.5）。
- 全局参数每次力评估现取、按值传入：`setParameter` 下一次力评估生效（实验 1.13e-9 nm vs 晚一步 2.11e-3 nm）。
- 模块自己捕获 CUDA Graph 时，参数值会被固定在捕获时，要在 manifest 声明 `cuda_graph_invalidation`。
- M4 的任务声明不变：gather → module → scatter；模块内部用到哪些原子不进 IR（IR 只到任务与缓冲区一级）。

### 2.8 Tool S 的去留

`abi.tool_s` 保留不动（测试与历史结果都依赖它的缓冲区名）。等 `abi.module` 有了 `particle_params`，可以把 Tool S 模块的三个缓冲区改名后迁过来，再删 `abi.tool_s`；这一步不急，单独排。

### 2.9 表格（2026-11-03 加；用户对"先做路径 B 要用的 bias 表，可以吗？"答"可以"）

**状态（2026-11-03）**：已实现，冒烟通过（`experiments/2026-11-03_abi_module_loader/RESULTS.md` 末节：表格对照、中途改表、报错路径全过）。

**用途**：路径 B（MetaD / OPES / eABF）的 bias 是 1–3 维网格，段边界整体更新（`OPENMM_ES_REQUIREMENTS.md` 路径 B、E2）。对 runtime 来说就是"一块不小、偶尔整体更新的 double 数组"，所以做成通用的，不只给 bias 用。

**接口**（仅 `abi.module`）：

```cpp
int  f.addTable(name, shape);              // shape: 各维长度(vector<int>), 建 Context 前调用; 返回表下标
void f.setTableValues(index, values);      // values.size() == shape 各维之积, 行优先
void f.updateParametersInContext(context); // 已有: 连同每粒子参数一起上传全部表; 下一次力评估生效
```

**交给模块的东西**：

- 绑定：新标准缓冲区 `tables`（读，device，double[T]，T = 全部表元素数之和），有表才发。
- create JSON 加键 `"tables": [{"name": "bias", "shape": [nx, ny], "offset": 0}, …]`，offset 以 double 计。只加键、不改已有键，所以 `molink_abi_module` 仍为 1（只认已有键的模块不受影响）。

**语义**：
- 上传与每粒子参数同一路径（OpenMM context 内同步上传，排在 OpenMM stream 的工作之后），`updateParametersInContext` 之后的下一次力评估用新值。
- 建 Context 之后只能改值，不能改形状、加表：总长度变了，`updateParametersInContext` 报错。
- **插值、出界处理、周期轴都是模块的事**：runtime 只搬数，不知道它是样条网格。要和 OpenMM `Continuous*DFunction` 的样条一致，由模块自己实现或由宿主算好系数放进表。
- 同 OpenMM 的表：checkpoint 不含表的值，续跑时由使用者重新 `setTableValues`（openmm-ES 已把表存在 `state.json`）。
- **只改一段、只传改过的段（2026-11-27，openmm-ES `docs/design_opes_gpu_table.md` B6；`experiments/2026-11-27_boundary_binary/RESULTS.md` §5）**：
  - 新增 `f.setTableValuesRange(index, offset, values, module = 0)`：把 values 写进表的 `[offset, offset + len)`，其余不变；越界报错。
  - `updateParametersInContext` 不再整表上传：kernel 在主机上保留设备端表的完整镜像。第一次整体上传；之后每张表只把与镜像逐位不同的那段（从第一个不同的元素到最后一个不同的元素）拷进镜像并上传。每个 Context 各有一份镜像，所以多个 Context 共用同一个 Force 也对。
  - 构建 `build/b6-20261127T102558`；还没合进 openmm-ES 在用的构建。

**验收**：`abi_probe` 加可选的表 `w` 与每粒子参数 `g`：U = s·Σ 0.5 k_i w[g_i] |D_i|²。对照用 `CustomCVForce`（路径 B 现在就是这么用表的）：按 g 分组，每组一个 `CustomExternalForce` 作 CV E_g，表达式 `s*(w(0)*E0 + w(1)*E1 + …)`，w 为 `Discrete1DFunction`；改表用 `setFunctionParameters` + `CustomCVForce::updateParametersInContext`。（`CustomExternalForce` 自己不支持表，它的 `updateParametersInContext` 也只更新每粒子参数，已查 OpenMM 头文件。）检查默认值、改表后、动力学中途改表（对照"晚一步改"）。

### 2.10 CPU / Reference 平台：宿主中转实现（2026-11-04；用户对"给 `abi.module` 加 CPU / Reference 实现"答"1 是的"）

**状态（2026-11-04）**：已实现。原因坐实（对照 `abi.tool_s` 在 trigger 下报 "has no CPU implementation"），`abi.module` 的 minimize 不再报错；CPU / Reference 平台三方对照全过（`experiments/2026-11-03_abi_module_loader/RESULTS.md` 末节）。minimize 的判据改过一次，新判据已复跑通过（`runs/20261104T163859`，`test_abi_module_cuda` 121/121）。

**起因（读 OpenMM 36a30cb 源码确认的机制）**：`LocalEnergyMinimizer::minimize` → `ContextImpl::minimize` → 当前平台的 `MinimizeKernel`（CUDA 上是 `CommonMinimizeKernel`，L-BFGS 在 GPU 上跑）。`CommonMinimizeKernel::lbfgs()` 在起点或线搜索中途发现能量 `!(fabs(energy) < FLT_MAX)` 时，调 `evaluateCpu()`：先 `getPlatformByName("CPU")`，不行再用 `"Reference"`，用**同一个 System** `new Context(...)`。只有 CUDA 实现的 MOLINKForce 在那个 Context 里建不起来，所以报 "does not support all required kernels"（`experiments/2026-11-03_perf_overview/RESULTS.md` 末节）。

**做法**：CUDA 插件同时给 CPU 平台（总是）和 Reference 平台（那里还没有 MOLINKForce 实现时）注册 `HostCalcMOLINKForceKernel`。它只接 `abi.module`：每次力评估把平台数据里的坐标（CPU 与 Reference 共用 `ReferencePlatform::PlatformData`：system 序、未折回）转 float 拷到 GPU，调**同一个** C ABI 模块（同一张标准缓冲区表、同一份 create JSON），再把力与能量拷回、加进平台的力数组。只为兜底与验证，不求快。其他后端在这两个平台上照旧报 "has no CPU implementation"。

- CUDA context：初始化时记下当时的当前 context，之后上传、计算、释放都在它里面，保证同一份显存同一个 context 分配和释放。
- `kokkos.restraint`、`abi.tool_s` 不在这次范围内：它们退回 CPU 时仍会报错（`kokkos.restraint` 的 Kokkos Reference 实现在 host 构建里，CUDA 运行时一般不装载）。

**验收**：`test_abi_module_cuda` 新增 CPU / Reference 平台三方对照；minimize：用一个能量为全局参数 `big` = 1e39 的 `CustomExternalForce` 触发兜底（直接写常数 1e39 会被 CUDA 编成 float 字面量、编译报错）（GPU mixed 下 float 溢出为 inf；CPU 平台按 Reference 实现、double，有限，力为 0）。`abi.module` 须能 minimize；对照：不带 MOLINKForce 时 OpenMM 自己的兜底能 minimize，`abi.tool_s` 在同一输入上报 "has no CPU implementation"（说明确实另建了 CPU Context），没有 trigger 时 `abi.tool_s` 能 minimize（说明不溢出就不兜底）。
（最初用两粒子重叠作 trigger 不行：CPU 平台的 nonbonded 也按 float 算，力约 2.5e46 一样溢出，OpenMM 自己就报 "infinite or NaN"；那种体系本来就救不回来，与 MOLINK 无关。）

## 3. openmm-ES 的 φ/ψ 模块要改的地方（对齐用，由对方改）

1. create 里从 `config.torsions` 读原子（现在是顶层 `torsions`），用 `n_atoms` 在 create 时查越界。
2. 全局参数名从顶层 `globals` 读（runtime 给的，已是这个键），核对个数 = 2·n_cv。
3. `cv_values` 不在标准表里：留着可以（runtime 不发，模块当可选），也可以删。
4. 跨分子 CV 用 `box`（周期体系时 runtime 会发）。现在的 φ/ψ 是分子内的，不需要。
5. manifest 的 `torsions` / `globals` 两行删掉（那是实例配置，不是能力声明）；`buffers` 改成 §2.3 的名字（现在已经一致）。

## 4. 实施步骤与验收

| 步 | 做什么 | 验收 |
|---|---|---|
| 1 | §2.6 A：SWIG 包装 `MOLINKForce`（产物在构建目录，走 `PYTHONPATH`，不装进 `openmm_dev`） | Python 里建 `MOLINKForce`、加进 System、`setParameter` 生效，结果与 C++ 路径一致 |
| 2 | C++：`setModuleConfig`、拼 §2.4 的 JSON、`addPerParticleParameter` + `particle_params`、`box` | — |
| 3 | 新的 SDK 示例模块 `sdk/examples/abi_probe/`：每粒子 (k, x0, y0, z0) 谐和约束 + 全局缩放 + 用 `box` 做最小镜像 | molink 自己的验收模块，不依赖 openmm-ES；对照带同名全局参数的 `CustomExternalForce`，三精度 × 真空 / 三斜，判据沿用 `test_kokkos_force_cuda` 的公式 |
| 4 | 回归 | 现有 7 个测试全文 0 行不同 |
| 5 | openmm-ES 按 §3 改模块，在 Python 里经 B（或 A）端到端跑路径 A | 对方的对拍基准（20 帧 × 2 组参数），容差由对拍方写明依据 |

步 1、3、4 需要 GPU 的部分都是冒烟规模（几分钟，2080 Ti 即可）。

## 5. 对契约的影响

不改 `abi.h`，不改契约字段的含义。新增的是两个约定：§2.3 的标准缓冲区表、§2.4 的 create JSON 格式。它们属于"`native_c_abi` 模块怎么和 runtime 交接"，将来应写进契约 v0.3（与 `CONTRACT_v0.3_DRAFT.md` 的 `force_accumulation: own_buffer`、`physics.coordinates: unwrapped` 是同一处）。**写进契约要用户说"加"**；在那之前它们只是 `abi.module` 这个后端的实现约定。

## 6. 待用户决定

1. ~~本设计（§2.2–§2.5）可以照做吗？~~ 已按它实施（见文首状态）。
2. ~~Python 侧先走 B 还是直接 A。~~ **已定：A**（§2.6）。
3. §2.3 / §2.4 两个约定是否写进契约 v0.3（说"加"）。
4. ~~create 失败原因怎么传给 runtime。~~ **已定**（用户 2026-11-03："加一个嘛"）：可选符号 `molink_module_create_error`，见 §2.5。

## 未确认（Claude 推断）

- B 路线：OpenMM Python 对未知 Force 子类返回基类 `Force` 后，`system.addForce` 的所有权转移是否正常、插件序列化代理能否在 Python 进程里注册成功，都没试过。
- `forces` 由模块写满 3N（而不是 runtime 清零），对只碰几个原子的 CV 模块是一次 3N 的 memset；DHFR 上实验每步开销在噪声内，更大体系没测。
- 模块只碰少数原子时，gather / scatter 仍扫全部 N 个原子；可以加"模块声明原子子集、runtime 只搬子集"的优化，但现在没有开销依据，不做（ARCH §13）。
