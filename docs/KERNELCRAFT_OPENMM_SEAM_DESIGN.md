# KERNELCRAFT 计划接进 MOLINKForce（MOL-1 / M-D 第一段）设计稿

> **2026-12-07 状态（整理文档时补）**：下面"第二段没开始"已过时。第二段代码基础 D1–D6 已做（`experiments/2026-11-22_md2_foundation/`），二面角 + cos/sin 算子（ABI 12）已做（`experiments/2026-11-23_md2_torsion/`）；CSE 只到报告，lowering 未做（`docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §2）。

> **状态（2026-11-20）**：用户对 §7 答"可以"（接口选 A、先做第一段）。第一段第 1–3 步已做，见 `experiments/2026-11-20_md_force_region/RESULTS.md`（第 2 步 10 行全 PASS；第 3 步 5090 计时：32 个 CV 时融合 +18.5 µs/步，对比 OpenMM 原生 +391 µs；2 个 CV 时 OpenMM 原生更便宜）。第二段（对齐 openmm-ES CV 语义 + CSE）没开始。**与 §3.1 不同**：没有新增 `force_region` spec 形态，直接复用 lower() 的 boot 力块。 来由：`docs/INDEX.md` §6.2 M-D、`docs/archive/docs/CODE_GAPS_2026-11-20.md` MOL-1。
> 对应 RFC §11 的"路径 B：OpenMM 插件实验"。RFC 原话："普通 Force plugin 并不自动拥有 OpenMM 整个 timestep 的全局调度权。
> 因此插件内加速不等于已经实现了全步编译器……不应混淆这两种成果。"本稿只做路径 B。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §2–§5 | 接口、两段施工、验收 |
| `compiler/kernelcraft/backends/cuda/kc_api.h` | KERNELCRAFT 的 C ABI：fp64、没有 stream 参数、单算子函数只发射不同步 |
| `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3–§2.5、`docs/MULTI_MODULE_FORCE_DESIGN.md` §3.1 | 本稿把 KERNELCRAFT 包成一个 abi.module；模块一侧约定照用 |

## 0. 用户原话

- 2026-11-20（对"M-D：先把 KERNELCRAFT 接进 MOLINKForce"）："可以 （ 依旧是 做到小的cv fuse 大的cv 单着是吧"
  → 本窗口答"是"。依据是 RFC §8.1（小的局部几何 CV 是强融合候选，RMSD / path / MLP 不默认融合）、V1-2 合法性规则 FL-2（全局归约是边界），
  以及 V1-6 的反例（大 contact 硬融合慢 18–56 倍，成本模型拒绝）。
- 2026-11-20（对 openmm-ES 窗口说，经转述）："你把他的分工全部丢过去"。openmm-ES 对 M-D 的要求（`openmm-ES/docs/design_cvgraph.md` §0.3）：
  CSE 的输入语义以 openmm-ES `docs/physics_contract.md` §1 为准，openmm-ES 的计划报告作为对拍参照。

## 1. 现状（2026-11-20 核实）

| 事实 | 出处 |
|---|---|
| KERNELCRAFT 是独立的 fp64 Velocity Verlet 步进器，`kc_exec_run` 在 C++ 里循环 nsteps，每步 `cudaDeviceSynchronize` | `kc_api.h:151-156`、`kernels/kc_runtime.cu:90`（子 agent 报 `executor.cu:200,299,258-320`，后者未逐行复查） |
| 单算子函数（`kc_cv_distance_bias`、`kc_cv_contact_bias`、融合模板 `kc_tpl_distance_batch` / `kc_tpl_contact_batch` 等）"只发射 kernel、不同步"，读写 `double*` | `kc_api.h:4`、`:39-62` |
| 没有 stream 参数；只有 C++ 内部的 `kc_set_stream` / `kc_stream()`，默认 stream 0 | `kernels/common.cuh:16-17`、`kc_runtime.cu:14-15` |
| 用户 spec 能写的算子只有 `harmonic_bond`、`lj_cutoff`、`cv_distance_bias`、`cv_contact_bias`、`rmsd_observer`（RMSD 只观测，不加偏置） | `api/operators_registry.py:87-139` |
| 融合：batch 只对 `cv_distance_bias`、`cv_contact_bias`；`rmsd_observer`、`energy_reduce`、`cv_contact_bias` 不进 chain | `analysis/fusion.py:32-35`（子 agent 报，未逐行复查） |
| PBC 只有正交盒、最小镜像；box 是 device `double[3]`（**2026-12-09 起 ABI 14**：box 是 `double[6]` 约化三斜盒，见 `experiments/2026-12-09_kc_host_boundary/RESULTS.md`） | `kc_api.h:12`、`common.cuh:43-49`（子 agent 报） |
| 没有任何把 KERNELCRAFT 计划放进 OpenMM Context 跑的代码；OpenMM 8.6.1 只用作逐算子的外部 oracle | 子 agent 查 `compiler/kernelcraft` 与 `projects/openmm-kokkos/src`（未复查） |
| openmm-ES 的 CV（coordination、hydration、Steinhardt、PATHMSD、嵌套 combine…）KERNELCRAFT 一个都没有 | 对照上面的算子清单 |

## 2. 接口选择：把 KERNELCRAFT 包成一个 abi.module（推荐），而不是在插件里新写后端

| | A：包成 abi.module（`libkernelcraft_module.so`） | B：插件里新写原生后端 "kernelcraft" |
|---|---|---|
| 做法 | 模块实现 `molink_module_create / bind / enqueue`；create 时收到离线编译好的计划，enqueue 时在 runtime 给的 stream 上按计划发射 KERNELCRAFT kernel | 新 `MolinkCudaBackend`，直接读 `posq`，直接写定点力缓冲 |
| 改 MOLINKForce / 插件 | 不改。M-B 已支持和其他模块挂在同一个 Force 里 | 改插件、后端表、构建，KERNELCRAFT 进插件构建 |
| 每步额外开销 | float→double 坐标转换、double→float 力转换各一个 kernel；外加 abi.module 的固定开销（gather / scatter，约 3–4 µs/步，M-B 实测） | 没有转换；直接读写 OpenMM 内部布局 |
| 风险 | 低；OpenMM 内部布局只在 runtime 一处（RFC §19 第一条风险） | KERNELCRAFT 直接依赖 OpenMM 内部布局 |
| CPU / Reference 兜底、XML、SWIG | 现成（宿主中转直接调模块） | 要另写 |

**推荐 A。** 转换的代价实测之后，若在关键路径上占大头，再考虑 B（ARCH §13）。

## 3. 设计（A）

### 3.1 离线：KERNELCRAFT 编"力区域计划"

- 新的 spec 形态 `kind: force_region`（step spec schema 升一版）：只有 `operators`，没有 `integrator`。
  frontend 不再自动加 `vv_*` 和 `kinetic_energy`；`force_zero` 只清模块自己的 double 力缓冲。
- 现有 pass 照用：elaboration、epoch、effects、Verifier、DAG、融合候选（`fusion.propose`）、成本模型（`cost.select`）、lowering。
- 输出"计划 JSON"：slot 表（缓冲区名、类型、大小）+ launch 记录（`op, slots[12], ints[4], dbls[4]`，与 `kc_launch` 同构）+ 全局参数映射（§3.3）+ 计划解释（RFC §14：融合了什么、拒绝了什么、为什么）。
- 计划 JSON 就是模块的实例配置：`MOLINKForce.setModuleConfig(plan_json)`。runtime 不解析它，ABI_MODULE_LOADER §2.4 照旧。

### 3.2 模块：`libkernelcraft_module.so`

| 时机 | 做什么 |
|---|---|
| create | 解析计划 JSON；核对 `n_atoms`、`periodic`、`globals` 的个数和名字；分配 slot（double 坐标、double 力、box[3]、能量分量、scratch）；三斜盒报错（KERNELCRAFT 只支持正交盒）。**2026-12-09 起**：box 写 6 个数，支持三斜盒；设备守卫标志放映射 pinned 内存，enqueue 开头检查，另导出 `molink_kc_check_device_error` 供提交前检查（`experiments/2026-12-09_kc_host_boundary/RESULTS.md`） |
| bind | 记下 positions（float[3N]）、forces（float[3N]）、energy、globals（host）、box（host[9]） |
| enqueue | `kc_set_stream(stream)`；float→double 坐标（一个 kernel）；box 三个对角元异步拷到 device（非对角元非零就报错）；清 double 力；按 launch 记录发射（融合模板或单算子）；`energy_reduce`；double→float 力写满 3N、能量写进 `energy`。**全程不同步 host** |

- 坐标是未折回的（abi.module 约定），KERNELCRAFT 自己做最小镜像，两者兼容。
- 精度：输入坐标是 float，KERNELCRAFT 内部 fp64，输出力是 float，再由 scatter 转成 2^32 定点。
- KERNELCRAFT 静态链接 CUDA runtime：要核实它在 OpenMM context 为当前时发射正常（AbiToolSCuda 的模块都是在 OpenMM context 为当前时调用）。§5 第 1 步验证。
- 不调用 `kc_exec_run`。新增一个只发射、不同步的入口 `kc_exec_forces(slots, launches, n, stream)`，复用 `executor.cu` 的 op 分派。C ABI 只增不改，ABI 10 → 11。

### 3.3 参数与时序（openmm-ES 的 D1 要求）

- bias 参数（k、d0、c0…）现在是 launch 记录里按值写死的 `dbls`。改成：计划 JSON 声明"第 j 个 launch 的 dbls[i] 取 globals[g]"，enqueue 时用本次的 globals 填进去。
  这样 `Context.setParameter` 下一次力评估就生效，与 abi.module 现有约定一致（ABI_MODULE_LOADER §2.7）。
- 不在模块里捕获 CUDA Graph（M-A 第 0 步结论）。

### 3.4 "小 CV 融合，大 CV 单独跑"在这里怎么体现

由 KERNELCRAFT 现有的合法性规则和成本模型决定，模块不另写规则：distance 类 batch 融合；contact 视规模由成本模型选（V1-6 已有拒绝的例子）；RMSD 类保留归约边界。
计划解释写进 create 日志和计划 JSON，验收时检查。

## 4. 两段施工

**第一段：打通接口（用 KERNELCRAFT 现有的 distance / contact）**

| 步 | 内容 | 验收 | 机器 |
|---|---|---|---|
| 1 | `kc_exec_forces`（ABI 11）+ `force_region` spec + 计划 JSON 导出 | KERNELCRAFT 现有测试全过（ABI 10 函数不变）；同一 spec 用 `force_region` 导出的计划，与原执行器的力和能量逐位相同（同为 fp64、同一 kernel） | 181 或 fulda |
| 2 | `libkernelcraft_module.so`（create / bind / enqueue，参数映射） | DHFR + N 个 distance + M 个 contact bias：与同一 Context 里的 OpenMM `CustomBondForce` / `CustomCVForce` 对照，力和能量在 float 输入误差内；`setParameter` 下一次力评估生效（"晚一步"对照）；读 checkpoint；原子重排后 | 冒烟 181，fulda 复测 |
| 3 | 计时：同一 Context 内 KERNELCRAFT unfused vs fused vs 等价的 OpenMM Custom*Force（2 / 8 / 32 个 CV） | 分别报告编译、Context 建立、稳态每步、完整作业时间（CODE_GAPS MOL-1 完成条件） | 先报计划表 |

**第二段：对齐 openmm-ES 的 CV 语义（这才是 openmm-ES 要的 M-D）**

- 把 `physics_contract.md` §1 的 CV 定义（单位、PBC、周期、组点链式规则、coordination 的开关函数……）一项项变成 KERNELCRAFT 算子，每项有 oracle。
- 加 CSE pass（RFC §2 的 Canonicalization / CSE，V1 未实现）：同一个 pair、组点、MSD 条目只算一次。用 openmm-ES 的 CVGraph 计划报告（请求数 / 唯一数）对拍。
- 先做哪几种 CV，按 openmm-ES 实际作业里的开销排序决定，另出计划给用户定。本稿不展开。

## 5. 明确不做

- 不让 KERNELCRAFT 接管积分、约束、PME 或 OpenMM 自己的力（那是路径 C，RFC §11）。
- 不在第一段宣称"整步编译"的收益：只报告"同一 Context 里 CV 区域的附加成本"。
- 不改 `abi.h`、MOLINKForce 和插件。
- 不改 KERNELCRAFT 已有的 ABI 10 函数（只新增）。

## 6. 风险

- float 输入：KERNELCRAFT 的 fp64 精度被 float 坐标限住（与其他 abi.module 相同）。验收判据按 float 输入误差定，不按 fp64。
- 静态 CUDA runtime 与 OpenMM context：没验证过（§3.2）。不行的话改成动态链接 cudart（同 abi_probe 的做法）。
- `cv_contact_bias` 的 scratch 是 na×nb：大组时显存会很大，第一段只用小组。
- 转换 kernel 可能吃掉融合的收益：DHFR 上 N 个原子的 float↔double 转换各一遍，在 M-B 测到的每模块固定开销量级。第一段第 3 步实测。

## 7. 待用户决定

1. 接口选 A（包成 abi.module）吗？
2. 先做第一段（用现有 distance / contact 打通、实测），第二段（对齐 openmm-ES 的 CV 语义 + CSE）等第一段出结果后再出计划，可以吗？

## 8. 任意新 CV 怎么接入、怎么判定（第二段设计；2026-11-20 起草，未开工）

用户原话（2026-11-20）："我们 是不是 需要加一个 fuse 不 fuse 的 判据？ 还是说 如果 cv自己本身过于复杂时候也可以fuse"；
"主要是 任意加进来怎么判定"；"信息不够实在不行 加一个 自己的 benchmark 环节 然后告诉你（嗯）"。

原则：不给单个 CV 手写规则，判定只靠"它自己的声明 + 实测成本"。

| 层 | 判什么 | 怎么判 | 信息不够时 |
|---|---|---|---|
| 1 合法性 | 能不能和别的算子融合、哪里必须断开 | 新算子接入时声明效应：读哪些原子、写不写力、有没有全局归约、用不用邻居表、临时空间多大。合法性规则（FL-1…FL-4）按声明自动判：全局归约处断开，归约前的部分可以融合 | 没声明效应的当黑盒，不参与融合，单独作为一个模块跑（RFC §1.2） |
| 2 收益 | 融合、不融合、不走 KERNELCRAFT（留在 OpenMM 原生或 CV 自己的模块）三者里哪个最便宜 | 成本模型用每种算子的标定成本算各方案的总成本，KERNELCRAFT 路径要计入固定开销（第一段实测约 10 µs/步，DHFR，5090） | **自己跑 benchmark**（用户 2026-11-20）：对这组 CV 在当前机器上把几种候选方案各短跑一段、实测，按实测选；同时把实测数和据此做的选择报出来（写进计划解释，并在 create 日志 / 运行报告里给用户看），不悄悄退回 |
| 3 兜底 | 选中的方案在真实作业里是不是真的不慢 | 作业开始时短跑几百步核对；慢了就换回备选。只在剩余步数够把编译成本摊回来时才切换（RFC §6.3） | 同第 2 层：实测、报告 |

复杂 CV（一个 CV 本身要算好几步）：
- 没有全局归约的，多步可以融合成一个 kernel。现成例子：contact 的 4 步融成 `kc_tpl_contact_block`（V1-6），组小时更快，组大时由成本模型拒绝。
- 有全局归约的（RMSD、path CV），按"局部融合 + 全局归约边界"分段（RFC §3.1 F5、§22 Q3）。
- openmm-ES 的复杂 CV 大量重复用同一批原子、同一批 pair，主要收益来自 CSE 加共享读取（RFC §3.1 F2）。

现状与缺口：合法性规则和成本模型都已经有，但只覆盖 5 种内置算子。缺：
1. 新算子的注册入口和效应声明（RFC V3 Plugin Capability Contract）；
2. 安装时 / 首次使用时的自动标定；
3. 成本模型里的"KERNELCRAFT 路径固定开销"和"备选后端成本"两项；
4. 信息不够时的自跑 benchmark 加报告（用户要求）。
这些都放进第二段的施工计划，开工前另报。

**2026-11-22 更新**：上面 4 个缺口加上 CSE 的识别与报告，已按 `docs/PLAN_2026-11-22_MD2_FOUNDATION.md`（D1–D6）实施，冒烟通过，
见 `experiments/2026-11-22_md2_foundation/RESULTS.md`。具体 CV 算子与 CSE 的 lowering 还没做（等 PTP1B 的 CV 清单）。

**2026-11-23 更新**（用户："molink 做"二面角 + cos / sin"示范"）：第一批算子 `cv_torsion_bias`（φ / c·cos / c·sin，含批量模板，ABI 12）已实施。
180 上 PTP1B C2 的 20 个 CV：与 OpenMM 原生（double）在判据内，与 ost_geom_bias 能量和力完全相同；每步附加 KERNELCRAFT 融合 +30.1 µs、ost_geom_bias +37.4、
不融合 +133、OpenMM 原生 +543；decide 在 OpenMM 里三方自选选中融合。fulda 5090 上：融合 +8.2、ost_geom_bias +19.1、不融合 +102、原生 +439 µs。见 `experiments/2026-11-23_md2_torsion/RESULTS.md`。CSE 的 lowering 仍未做。

## 未确认（Claude 推断）

- 转换开销与 abi.module 固定开销加起来，会不会抵消小 CV 融合的收益：没测。
- openmm-ES 的 CV 里哪些在 KERNELCRAFT 的融合规则下能融合：没逐项分析。
