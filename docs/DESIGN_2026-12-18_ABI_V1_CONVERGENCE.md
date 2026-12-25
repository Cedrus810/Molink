# MOLINK C ABI v1 收敛与物理量扩展设计稿

> **状态：S1–S4 已实施，验收通过（2026-12-22）**，结果见 [`experiments/2026-12-22_abi_v1/RESULTS.md`](../experiments/2026-12-22_abi_v1/RESULTS.md)。§6 三项由本窗口按设计稿的建议定（用户 2026-12-22 的原话只有"然我们继续往下干"，没有逐项表态）：主版本保持 1；virial 存 ∂E/∂h；定点力用 OpenMM 布局。
> **与下文不同的地方以 RESULTS.md 为准**：传给模块的版本号不变，次版本由模块自报；没声明 `triclinic` 的旧模块不拦；定点力先进模块自己的缓冲再整数相加；每原子能量没有做成共享缓冲。
> 定位：通用计算基底（遵循 2026-12-16 分工：增强采样方法与 CV 语义留在 openmm-ES，MOLINK 负责通用模块契约、执行与验证）。

## 必读

| 文件 | 为什么读 |
|---|---|
| `sdk/include/molink/abi.h` | 现行 C ABI v0.1 头文件（尚为 skeleton，未收录 11–12 月长出的扩展符号） |
| `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3–§2.5 | 现行标准缓冲区表、create JSON、`MOLINKForce("abi.module")` 约定 |
| `docs/MODULE_DATAFLOW_DESIGN.md` §4、§9 | 共享 GPU 缓冲与 `molink_module_buffer_contract` 语义契约 |
| `projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp` | 插件侧 `dlsym` 装载、绑定与 scatter 现行实现 |
| `molink/runtime/commit_checks.py` | 提交前检查登记表与按 Context `tag` 作用域机制 |
| `molink/forces/entries/module_graph.py` | 当前硬编码 `_CHECKS` 符号名做提交前检查的现状 |

---

## 1. 要解决的问题

经过 11–12 月的快速迭代，`abi.module` 已经承载了 KERNELCRAFT、JAX-MLP、edge_builder 以及未来的 cuPotential / H-DEX 等多类模块，但底层 C ABI 出现了四类债务：

1. **扩展符号碎片化，runtime 被迫按模块特判**：
   - `AbiToolSCuda.cpp` 通过 `dlsym` 探测 `molink_module_create_error`、`molink_module_buffer_contract`，但二者未写入 `abi.h`。
   - 提交前异步错误检查更分散：`module_graph.py` 里硬编码了 `molink_jax_mlp_check_overflow_tag` 和 `molink_kc_check_device_error_tag`；每新增一类会异步报错的模块，都要改 Python 入口的符号白名单。
   - `jax_mlp` 的溢出检查尚未完成多 Context 隔离（`PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` P1.1 遗留项）。
2. **缺少模块能力自报（Capabilities）**：
   - 插件无法在建 Context 前知道模块是否支持三斜盒、是否多 Context 安全、是否可被 CUDA Graph 捕获、期望什么精度的力缓冲区，只能靠运行时出错或外部人工配置。
3. **力缓冲区被锁死在 `float32[3N]`**：
   - 现有标准缓冲 `forces` 为 `float32[3N]`。未来挂接 NVIDIA `libcupo`（原生输出 OpenMM 格式的 `int64` 定点 $2^{32}$ 力）或高精度物理/ML 势能时，强转 `float32` 会引入无谓的拷贝与精度损失。
4. **物理量输出不完整**：
   - 当前标准缓冲只有总标量 `energy`（`float64[1]`）与总力 `forces`，缺少解析维里/应力 `virial`（`dE/dh`，各向异性压控与弹性性质必需）和原子级能量 `atom_energies`（ML/MM 边界切分、H-DEX 通道分解与局部分析必需）。

---

## 2. 边界与不做

- **做**：向后兼容地收敛 `abi.h` 为 v1.0（保留所有 v0.1 必选符号签名不变）；把既有可选扩展符号标准化；增加统一状态检查、能力发现、可选高精度力通道、以及 `virial` / `atom_energies` 标准缓冲。
- **不做**：不破坏现有已编译的 `.so`（v0.1 模块不导出新符号时按旧口径照常运行）；不把 OpenMM / CUDA / Torch / JAX 类型引入 `abi.h`；不在本稿里实现 CUDA Graph 捕获（只预留能力声明位）。

---

## 3. 设计

### 3.1 版本与兼容性规则

- `abi.h` 保持 `MOLINK_ABI_VERSION` 主版本 `1`：
  - v0.1 模块（`0x00010000u`）：继续只实现 `create / destroy / describe / bind_buffers / select_variant / enqueue / last_error`。
  - v1.0 模块（`0x00010100u`）：除 v0.1 必选符号外，按需导出下列标准可选符号；runtime 全部通过 `dlsym` 探测，缺省回退到 v0.1 语义。
- 插件在 `molink_manifest_desc.abi_version` 中传入 runtime 支持的最高同主版本号，模块检查主版本一致即可，不得因次版本更高而拒载。

### 3.2 收敛后的标准可选符号（写入 `sdk/include/molink/abi.h`）

```c
/* 1. create 失败时的诊断信息（已有实现，正式入头文件） */
const char* molink_module_create_error(void);

/* 2. 共享缓冲语义契约（已有实现，正式入头文件；返回扁平 JSON 或 NULL） */
const char* molink_module_buffer_contract(const molink_module* m,
                                          const char* buffer_name);

/* 3. 能力自报（新增）：返回静态或模块持有的 JSON 对象字符串。
 * 建 Context 阶段由 runtime 调用一次，不引入热路径开销。 */
const char* molink_module_capabilities(const molink_module* m);

/* 4. 统一异步状态/健康检查（新增）：
 * 取代各模块私有的 *_check_overflow_tag / *_check_device_error_tag。
 * 返回 MOLINK_OK 表示正常；非 OK 时将人类可读原因写入 msg_buf（以 '\0' 结尾）。
 * 语义：不阻塞正常路径的 enqueue；只在段边界 / 提交前（写输出、写 checkpoint 前）
 * 由 runtime 经 MOLINKForce 统一轮询该 Context 下所有模块的句柄。 */
molink_status molink_module_check_status(molink_module* m,
                                         char* msg_buf,
                                         size_t msg_cap);
```

#### 统一状态检查如何消除多 Context 隔离问题
- 过去 Python 侧通过 `ctypes.CDLL` 调模块全局符号 + `tag` 字符串查表，模块内部必须维护全局 `tag -> state` 映射，`jax_mlp` 至今未完全按实例隔离。
- 改为 `molink_module_check_status(m, ...)` 后，检查直接作用于 `MOLINKForce` 在对应 OpenMM `Context` 内持有的 `molink_module*` 实例句柄：
  1. `MOLINKForce` 在 C++ 侧提供 `checkModuleStatuses(Context&)`（SWIG 暴露给 Python）；
  2. `molink.runtime.commit_checks` 只需对当前 `Context` 里的每个 `MOLINKForce` 调一次 `checkModuleStatuses(context)`，彻底去掉 `module_graph.py` 里的 `_CHECKS` 白名单，且天然实现多 Context 100% 隔离；
  3. 旧模块未导出 `molink_module_check_status` 时，Python 入口保留旧符号回退，逐步迁移后下线。

### 3.3 能力声明 JSON 协议（`molink_module_capabilities`）

返回轻量扁平 JSON（插件只读少量固定键，不引入重型解析器；未声明的键取保守默认值）：

```json
{
  "abi_minor": 1,
  "force_formats": ["float32", "int64_fixed_2p32"],
  "outputs": ["energy", "virial", "atom_energies"],
  "triclinic": true,
  "cuda_graph_safe": false,
  "multi_context_safe": true,
  "async_status_check": true
}
```

| 键 | 默认值（v0.1 模块） | runtime 如何使用 |
|---|---|---|
| `force_formats` | `["float32"]` | 选择与 OpenMM 平台匹配的最佳力缓冲通道（见 §3.4） |
| `outputs` | `["energy"]` | 决定是否分配并绑定 `virial` / `atom_energies` |
| `triclinic` | `false` | 体系为非正交三斜盒时，若模块声明 `false` 且无法回退，建 Context 时立即报错（而非静默算错最小镜像） |
| `cuda_graph_safe` | `false` | 未来 P3.5 CUDA Graph 捕获前的准入条件 |
| `multi_context_safe` | `false` | 多 Context 并发调度或单元测试核对 |
| `async_status_check` | `false` | 为 `true` 时，建 Context 自动将本 Force 挂入 `commit_checks` |

> 注：`triclinic` 对历史 v0.1 模块允许通过实例配置 `allow_legacy_triclinic: true` 兼容过渡，避免破坏旧测试。

### 3.4 高精度力通道扩展

在 `ABI_MODULE_LOADER_DESIGN.md` §2.3 标准缓冲区表上新增两个**可选**力缓冲名；每次力评估中，一个 `produces_forces = true` 的模块**恰好只绑定一种**力缓冲：

| 缓冲区名 | 位置 | 类型 / 形状 | 语义与累加规则 | 适用场景 |
|---|---|---|---|---|
| `forces`（已有） | device | `float32[3N]` | 交错 `(fx,fy,fz)`，kJ/mol/nm；模块写满覆盖，runtime scatter 到 OpenMM | 现有全部 v0.1 模块 |
| `forces_f64`（新增） | device | `float64[3N]` | 交错 `(fx,fy,fz)`，kJ/mol/nm；模块写满覆盖，runtime 在 mixed/double 下直累加 | 高精度势能、数值对拍 |
| `forces_fixed64`（新增） | device | `int64[3N]` | OpenMM CUDA 原生定点格式（$2^{32}$ 缩放，分平面 `[fx[N], fy[N], fz[N]]`，stride 由 create JSON `"force_stride"` 给出）；**原子累加（不清零）** | `cuPotential (libcupo)`、零拷贝直写 OpenMM 力缓冲 |

- **协商方式**：建 Context 时，若 `MOLINKForce` 允许且模块 `capabilities.force_formats` 声明支持 `forces_fixed64`（在 CUDA 平台）或 `forces_f64`（在 double 平台），runtime 优先选用更高精度/更低转换开销的通道，并把最终选定名写入 create JSON 的 `"force_buffer"` 键。
- **并发与确定性**：使用 `forces_fixed64` 直写 OpenMM 主力缓冲时，多 stream 并发下原子加顺序不确定；若用户要求逐位确定性（如回归对拍），可通过 `MOLINKForce.setDeterministicForces(true)` 强制走独立缓冲 + 按模块下标顺序归约（与 P3.3 现行语义一致）。

### 3.5 新增标准物理量缓冲：`virial` 与 `atom_energies`

| 缓冲区名 | 方向 | 位置 | 类型 / 形状 | 物理约定 | 何时绑定 |
|---|---|---|---|---|---|
| `virial` | 写 | device | `float64[9]` | 行优先 $3\times 3$ 盒矢量导数 $\frac{\partial E}{\partial h_{\alpha\beta}}$，单位 kJ/mol/nm（与 OpenMM `box` 行矢量定义对齐）；模块写满覆盖 | 上层请求维里/压控且模块声明支持 `"virial"` |
| `atom_energies` | 写 | device | `float64[N]` | system 序，每原子能量分量，单位 kJ/mol；所有原子求和应与标量 `energy` 一致（允许能量常数项按契约说明） | 上层请求原子能量（如 ML/MM、H-DEX、局部分析）且模块声明支持 `"atom_energies"` |

- **读取接口**：`MOLINKForce` 提供可选查询接口（或在 `module_graph` 共享缓冲中将 `atom_energies` 暴露为只读共享缓冲，供下游分析/通道分解模块直接消费，零 D2H 拷贝）。
- **HamiltonianIR 联动**：声明支持 `virial` 的模块在 H2 准入时增加盒矢量有限差分校验（$\frac{\partial E}{\partial h}$ vs 盒微扰 $\Delta E / \Delta h$）；声明支持 `atom_energies` 的模块校验 $\sum_i e_i = E$。

---

## 4. 验收标准

| # | 内容 | 判据 |
|---|---|---|
| V1 | 向后兼容（无 GPU + GPU） | 现有未修改的 v0.1 `.so`（`tool_s`、`abi_probe`、`kc_module-abi16`、`jax_mlp` 旧构建）在新插件下全量回归通过，输出逐位不变 |
| V2 | 统一状态检查与多 Context 隔离 | `jax_mlp` 与 `kc_module` 接入 `molink_module_check_status` 后，同进程交错运行两个 Context，向 Context A 注入边容量溢出/越界错误：A 在提交前以非零退出并保留旧 checkpoint，B 全程不受影响 |
| V3 | 能力检查负向测试 | 声明 `triclinic: false` 的模块挂到三斜盒 System 上，建 Context 时明确报错并指出模块名与 `triclinic` 字段 |
| V4 | 高精度力通道 | 用解析谐振/pair 探针实现 `forces_f64` 与 `forces_fixed64`，对照 FP64 参考：力误差从 `float32` 量级（~1e-6）降至 OpenMM 定点/double 精度上限（< 1e-10）；直写 `forces_fixed64` 消除一次 gather/scatter 转换 |
| V5 | `virial` 与 `atom_energies` | 周期体系下，`virial` 与盒矢量有限差分相对误差 < 1e-6；`sum(atom_energies) == energy`（相对误差 < 1e-12）；作为共享缓冲传给下游模块时无额外 D2H |
| V6 | XML 序列化 | 新配置项仅在非默认时写入 XML，旧配置 XML 输出逐字不变 |

---

## 5. 施工分步（建议）

1. **S1（头文件与插件探测）**：更新 `sdk/include/molink/abi.h` 为 v1.0，正式纳入 4 个可选符号；`AbiToolSCuda.cpp` 增加 `capabilities` 与 `check_status` 探测，`MOLINKForce` 暴露 `checkModuleStatuses`。
2. **S2（状态检查收口）**：`jax_mlp`（解决 P1.1 遗留的 per-instance 隔离）与 `kc_molink_module` 实现 `molink_module_check_status`；`commit_checks.py` 与 `module_graph.py` 切到统一检查，旧 `_CHECKS` 降级为兼容回退。
3. **S3（高精度力通道）**：插件支持 `forces_f64` 与 `forces_fixed64` 协商与绑定，补探针测试（为 cuPotential 铺路）。
4. **S4（物理量扩展）**：插件支持 `virial` 与 `atom_energies` 缓冲分配、绑定与读出，并在 HamiltonianIR H2 准入里增加对应有限差分与守恒检查。

---

## 6. 待用户定

1. **主/次版本号**：沿用主版本 1（`0x00010100u`、全向后兼容）是否满意，还是希望直接升到 `0x00020000u`？
2. **`virial` 约定**：优先采用盒矢量导数 $\frac{\partial E}{\partial h_{\alpha\beta}}$（对三斜盒和 JAX `grad(E, box)` 最自然），还是直接存对称应力张量 $\sigma = \frac{1}{V} h^T \frac{\partial E}{\partial h}$？建议存 $\frac{\partial E}{\partial h}$，由调用方按体积换算应力，避免分子数/体积耦合歧义。
3. **`forces_fixed64` 布局**：是否直接对齐 OpenMM CUDA 内部的 `long long` 分平面布局（`[N_padded * 3]`，零拷贝），以备后续 `cuPotential` 直连？
