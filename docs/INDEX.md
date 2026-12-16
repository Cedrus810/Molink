# MOLINK 文档索引（2026-12-07 整理）

> **[项目状态](STATE.md) · [分工与施工顺序](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md)（2026-12-16）**　增强采样全部归 openmm-ES，MOLINK 负责通用底座。
> **最新交接：[12 月 4 日](HANDOFF_2026-12-04.md)**（cuEquivariance 路线 B 正式接入、MACE-OFF24 移植与 fulda 计时、首次启动加速）。12-07 做的续跑修复、H2 力模块准入、pair_radial 只写在 STATE 和各自实验里。当前施工顺序见 [12 月 3 日后续施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md)。生产构建口径见 [11 月 30 日交接](HANDOFF_2026-11-30.md)。
> **运行 cuEquivariance 模型必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**（写在运行脚本里；用户 2026-12-04："写脚本但是务必文档提示之后所有人"；证据与适用范围见 [`experiments/2026-12-04_cueq_cache/RESULTS.md`](../experiments/2026-12-04_cueq_cache/RESULTS.md)）。
> **`docs/archive/` 已封存：不读、不扫、不当现状**（用户 2026-11-16："你直接锁上 再也不读  好多历史玩意儿"；2026-12-07："就是 你挪到 存档文件夹里  然后 你 工作的时候别扫。。。"）。递归搜索文档时排除它。2026-12-07 存入：论文草稿 v2–v4、11-18～11-27 的 6 份交接、`CODE_GAPS_2026-11-20.md`、本索引移出的历史段落 `INDEX_LOG_2026-11.md`。

## 0. 项目结构（三层，用户 2026-11-16）

| 部分 | 管什么 | 代码 |
|---|---|---|
| MOLINK（核心底座） | 模块接入、调度、进程与资源、契约、通用作业 runtime | `molink/`（manifest、`observer/`、`forces/`、`runtime/`、`jaxmlp/`；runtime 出处见 `molink/runtime/EXTRACTION.md`）；`projects/openmm-kokkos/src/`（`MOLINKForce`、`abi.module`、NeighborPairs）；`adapters/`、`sdk/` |
| HamiltonianIR | 物理语义、组合是否合理、插件准入 | `physics/hamiltonianir/` |
| KERNELCRAFT | step 内在 GPU 上怎么合 | `compiler/kernelcraft/`（当前 ABI 12，构建见 §4） |

## 1. 描述现有代码的设计稿与契约

| 文件 | 内容 | 代码 |
|---|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md`、`MOLINK_CONSTRUCTION_PLAN_v0.1.md` | ARCH 总设计稿与施工计划（10-25） | 部分实现（见下各行） |
| `docs/CONTRACT_v0.2.md` | 模块契约 v0.2（用户 10-29"加"） | `molink/manifest.py`：v0.1 force_provider + v0.2 三 kind |
| `docs/MERGE_KOKKOS_PLAN.md` | 与 openmm_kokkos 融合，`MOLINKForce` | `projects/openmm-kokkos/src/MOLINKForce.{h,cpp}` |
| `docs/ABI_MODULE_LOADER_DESIGN.md` | 通用 C ABI 装载器 `abi.module` | `projects/openmm-kokkos/src/` |
| `docs/NEIGHBOR_LIST_DESIGN.md` | 借 OpenMM 邻居表给 C ABI 模块 | `projects/openmm-kokkos/src/backends/NeighborPairsCuda.h` |
| `docs/MULTI_MODULE_FORCE_DESIGN.md` | M-B（含 M-C）：一个 MOLINKForce 挂多个 abi 模块 | 已实施；真实双模块对拍 `experiments/2026-11-22_mb_real_multimodule/` |
| `docs/MODULE_DATAFLOW_DESIGN.md` | P3.1 / P3.2：模块间共享 GPU buffer、模块依赖图（拓扑序）、`module_graph` 入口（2026-12-16） | 已实施；验收 `experiments/2026-12-16_module_dataflow/RESULTS.md` |
| `docs/MOLINK_ASYNC_EXECUTION_DESIGN.md` | MOLINKForce 异步执行（`setAsyncExecution`，默认关） | 已实施；5090 DHFR 每步省 31.4 µs `experiments/2026-11-24_molink_async/` |
| `docs/JAXPBSA_OBSERVER_DESIGN.md` | JAXPBSA observer + sidecar | `molink/observer/` |
| `docs/RUNTIME_DESIGN.md` | 通用作业 runtime（段循环、联合 checkpoint） | R1/R2/R4 已做；R3 推迟；R5 在 openmm-ES 侧。**改 `molink/runtime/` 的行为前先通知 openmm-ES**（他们的 SegmentRunner / SidecarRunner 是我们的子类） |
| `docs/JAX_MLP_DESIGN.md` | JAX MLP `force_provider` | 已做到 DPA4 与 `JaxForce`，详见 JAX 底座计划行（§2） |
| `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` + `docs/KERNELCRAFT_DESIGN_SUITE.md`（V0 套件索引）+ `docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md` | KERNELCRAFT RFC 与 V0 套件 | `compiler/kernelcraft/`；V0、V1 证据 `experiments/2026-11-1{3,4,5}_kernelcraft_*/` |
| `docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md` | KERNELCRAFT 力区域经 abi.module 接进 MOLINKForce（M-D） | 第一段：`experiments/2026-11-20_md_force_region/`（DHFR，32 CV 融合 +18.5 µs / 不融合 +254 / 原生 +391）；第二段代码基础 D1–D6 `experiments/2026-11-22_md2_foundation/`；二面角 + cos/sin（ABI 12）PTP1B C2 `experiments/2026-11-23_md2_torsion/`。❌ CSE lowering |
| `physics/hamiltonianir/docs/PROJECT_DESIGN.md`、`semantics.md` | HamiltonianIR 设计与可执行契约 | `physics/hamiltonianir/src/` |
| `physics/hamiltonianir/docs/adr/ADR-006…008` | 观测插件 `observable_record`、插件登记与退出、**力模块准入（ADR-008，2026-12-07 接受）** | `plugins/`；`molink/observer/admission.py`；H2 首例 `experiments/2026-12-07_h2_force_admission/` |

## 2. 施工计划、草稿与实验

| 文件 | 内容 | 状态 |
|---|---|---|
| [12 月 3 日后续施工清单](PLAN_2026-12-03_MOLINK_REMAINING_WORK.md) | 续跑修复、KERNELCRAFT CSE 与实际偏置、HamiltonianIR 力模块准入、联合验收 | 续跑两处已修 `experiments/2026-12-07_resume_fixes/`；H2 首例已做；其余未做 |
| [路线 B 详细设计](DESIGN_2026-12-03_CUEQ_ROUTE_B.md) | cuEquivariance 经 JAX 导出、在 OpenMM 进程内执行 | B0–B3 完成；正式路径代码未提交（见 STATE §3） |
| 路线 B 实验 | [cueq 探针与正式路径](../experiments/2026-12-03_cueq_probe/RESULTS.md)、[MACE JAX 移植](../experiments/2026-12-03_mace_jax/RESULTS.md)、[fulda 三臂计时](../experiments/2026-12-04_mace_fulda/RESULTS.md)、[首次启动加速](../experiments/2026-12-04_cueq_cache/RESULTS.md)、[pair_radial 每步削减](../experiments/2026-12-07_mace_pair_radial/RESULTS.md) | 5090：cueq 1.914 → 1.785 ms/步（pair_radial）；首个 Context 10–17 s |
| [A/B 施工方案](PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md) | A：JAX 势 + KERNELCRAFT bias 同 Context；B：cuEquivariance | A0–A4 已取证（`experiments/2026-11-27_jax_kc_combo/`），A3 判据与 A4 融合净开销待验证；B 见上 |
| `docs/PLAN_2026-11-23_JAX_OPERATORS.md`、`docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md` | JAX 作为 MLP 底座（openmm-torch 替代品） | ✅ 7 项全部完成（`experiments/2026-11-25_jaxmlp_base/`、`2026-11-25_jaxmlp_fulda/`） |
| `docs/PLAN_2026-11-22_MD2_FOUNDATION.md` | M-D 第二段代码基础 D1–D6 | ✅ 完成 |
| `docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` | JAXPBSA 准入 → 运行 → 退出 | ✅ 完成 `experiments/2026-11-18_h1_jaxpbsa_admission_probe/` |
| `docs/PLAN_2026-11-25_KC_CVPATH.md` | 让 KERNELCRAFT 连 cvpath 一起算（评估） | Claude 起草，建议先不做（收益上限推算 1–2 %）【用户是否审过未核实】 |
| `experiments/2026-11-27_boundary_binary/RESULTS.md` | 段边界二进制帧、`tables_<step>.npz`、B6 表分段更新 | C1–C3 已合入；B6 独立构建已测 |
| `experiments/2026-11-27_resume_divergence/RESULTS.md` | 直接跑对续跑不逐位相同 | 纯 OpenMM 可复现，与 MOLINK 无关 |
| `docs/CONTRACT_v0.3_DRAFT.md`、`docs/CONTRACT_v0.3_ES_DRAFT.md`、`docs/OPENMM_ES_REQUIREMENTS.md` | 契约 v0.3 设备层字段；openmm-ES 走 `periodic_update` 的补洞与需求（11-02） | 部分实现（`periodic_update` 校验、runtime）；v0.3 其余字段未实现【是否仍有效未核实】 |

## 3. 定位、论文、决策、交接

| 文件 | 内容 |
|---|---|
| `docs/PAPER_DRAFT_v5.md` | **当前论文草稿（2026-12-06）**：v4 + 路线 B、JAX + KERNELCRAFT 组合示例、段边界二进制。v0、v2–v4 已存档 |
| `docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md` | 项目定位与论文主线（11-07 两层口径；11-17 顶部 v2 更新块） |
| `docs/ADR_2026-11-16_THREE_LAYER_SPLIT.md` | 三层分工（方向 2026-11-17 用户确认；接口细节待定） |
| [12 月 4 日交接](HANDOFF_2026-12-04.md) | 路线 B 全过程与下一步 |
| [11 月 30 日交接](HANDOFF_2026-11-30.md) | 生产验证与构建口径、`resume_from` 失败复现 |

## 4. 测试入口

- molink：`openmm_dev/bin/python -m pytest tests tests/observer tests/runtime`（2026-12-07：262 passed，`experiments/2026-12-07_h2_force_admission/RESULTS.md`）。
- HamiltonianIR：在 `physics/hamiltonianir/` 里 `JAX_PLATFORMS=cpu …/openmm_dev/bin/python -m pytest -q -p no:cacheprovider`（2026-12-07：292 passed，同上）。
- KERNELCRAFT：`KERNELCRAFT_LIB_DIR=build/kernelcraft-abi12 openmm_8.6_dev/bin/python -m pytest compiler/kernelcraft/tests`（Python 端要求 ABI 12；模块用 `build/kc_module-abi12`）。`build/kernelcraft`（ABI 10）、`build/kernelcraft-abi11` 保留不动（用户 2026-11-22："10的一套11 的一套"）。四个架构 sm_75 / 86 / 89 / 120（用户 2026-11-22："因为2080ti是 开发的 我们全是3090 4090 4080ti 5080 5090"）。最近一次全套：352 passed（2026-11-23，`experiments/2026-11-23_md2_torsion/RESULTS.md` §1）。

## 5. 并入的项目

`projects/openmm-kokkos/`（原仓 `/home/ruigengji/openmm_kokkos` 冻结）、`physics/hamiltonianir/`（原仓 `/home/ruigengji/HamiltonianIR` 冻结）；说明 `projects/README.md`。

## 6. 待做（用户点名，未开工）

### 6.1 cuPotential 挂接（2026-11-17 立项）

NVIDIA cuPotential：https://github.com/NVIDIA/cuPotential（v0.3.5，early access）。

用户原话（2026-11-17）：
- "我们 可以拿这个东西 来测项目和吸收技术"
- "1 和我们互补 2 正好认为 作为插件 可以做实验 他作为插件如何如何  然后（嗯 如何 解决 叫做不同版本兼容关系是加兼容层还是怎么搞 我没想好"
- "然后fulda 是的 我们181 183 是属于上古 不被驱动支持的东西了"；"好了  fulda 是 新的驱动"
- "等等。。。 这个可以挂上钩"
- "我们这个项目挂到todo里面  然后之后我要干这个项目"

已核实（2026-11-17，本机命令）：fulda RTX 5090 驱动 615.71.09（满足 ≥ R615）；181 驱动 580.196.07（580xx 分支，达不到 R615）；`openmm_dev` 带 cudart 12.9，`openmm_8.6_dev` 带 CUDA 13 系 cuFFT（libcufft.so.12）、env 内无 libcudart。

外部资料【未核实：子 agent 读 NVIDIA 文档与 LICENSE 后转述，未逐字核对】：
- 它管 LJ / PME / bonded / 自定义径向势（Lepton 表达式 → NVRTC + nvJitLink 链进邻居遍历）；KERNELCRAFT 管 CV 融合、不碰 LJ——两者互补。
- 自带 OpenMM 插件要 OpenMM 8.4 + Python 3.12 + CUDA 13.4；另有纯 C API `libcupo.so`（不透明句柄，调用方给 stream 和全部 device 内存，自建 cell list）。
- 力输出为 device int64 定点（2^32）、x/y/z 分平面、累加不清零；坐标 FP32；能量 FP64。
- 许可证：`libcupo.so` 与头文件为 NVIDIA 专有闭源（LICENSE-cupo.txt），禁止反编译（2.3）；**未经 NVIDIA 书面许可不得公开 benchmark / 性能结果（2.12）**；OpenMM 插件源码为 Apache-2.0。

开工时要做的（未排序）：挂接方式定稿；能否在 OpenMM 的 CUDA context 里跑；CUDA runtime 版本；替换 `NonbondedForce` 的准入（HamiltonianIR）；论文用数前的 NVIDIA 许可。

#### 未确认（Claude 推断）
- 经 `abi.module` 写一层薄模块调 `libcupo`，可不依赖 OpenMM 8.4、不往生产环境装包——即"兼容层就是 abi.module"。未写代码、未验证。
- 它的力格式与 OpenMM CUDA 内部力缓冲区相同（凭记忆）；走 `abi.module` 要转 float32，多一次转换、力降到 FP32。
- 物理项被它加速后，CV 开销占比上升，KERNELCRAFT 融合收益应更明显。未测。

### 6.2 openmm-ES 交来的公共执行底层 M-A～M-D

来源：openmm-ES 窗口 2026-11-20 的需求清单，全文在 `/home/ruigengji/openmm-ES/docs/design_cvgraph.md` §0.2、§0.3。用户原话（2026-11-20，对 MOLINK 窗口）："这些 都是 叫你 的 工作 因为 对面 搭建的时候 遇到了问题"。11-20～11-23 的对表与进度流水账已移到 `docs/archive/docs/INDEX_LOG_2026-11.md`。

| 项 | 内容 | 现状 |
|---|---|---|
| M-A | abi.module / MOLINKForce 层原生 CUDA Graph | 不做：MOLINK 发射不在关键路径，每步最多省约 2 µs（<1.5%）`experiments/2026-11-20_ma_launch_share/`；openmm-ES 同意（对方告知） |
| M-B | 一个 MOLINKForce 挂多个 abi 模块，共享 gather / scatter / 邻居表 | 已实现，真实双模块 mixed / double 对拍逐位相同；single、5090 性能未测。应用侧接入见 [openmm-ES V1.1](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md) |
| M-C | 跨 Force 共用邻居表 | 由 M-B 在同一 Force 内覆盖 |
| M-D | KERNELCRAFT 依赖图、CSE、融合编译经 abi.module 接进 MOLINKForce | 宿主接入、三方选择、二面角算子已实测（见 §1 SEAM 行）；CSE 只到报告，lowering 未做 |

留在 openmm-ES：S1 / S2 / S4 / S6、计划报告、CV 语义与 contract、R5 切换。
