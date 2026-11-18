# MOLINK 文档索引(2026-11-16 按代码核实后重写;2026-11-18 更新)

> 现状只看:`CLAUDE.md` → 本文 → 当前交接 `docs/HANDOFF_2026-11-18.md`。
> **`docs/archive/` 已封存:不读、不当现状**(用户 2026-11-16:"你直接锁上 再也不读  好多历史玩意儿";"完全清理")。
> "代码"列是 2026-11-16 逐项核实的结果(看的是代码,不是文档)。

## 0. 项目结构(三层,用户 2026-11-16)

| 部分 | 管什么 | 代码 |
|---|---|---|
| MOLINK(核心底座) | 模块接入、调度、进程与资源、契约、通用作业 runtime | `molink/`(manifest v0.1+v0.2 分发、ir、legality、scheduler、cache、cli、`observer/`、`runtime/`:R1/R2 从 openmm-ES 提取的段循环/worker/消息层/联合 checkpoint,出处见 `molink/runtime/EXTRACTION.md`);`projects/openmm-kokkos/src/`(`MOLINKForce`、`abi.module`、NeighborPairs);`adapters/`、`sdk/` |
| HamiltonianIR | 物理语义、组合是否合理、插件准入 | `physics/hamiltonianir/` |
| KERNELCRAFT | step 内在 GPU 上怎么合 | `compiler/kernelcraft/`(ABI 10) |

## 1. 描述现有代码的设计稿与契约

| 文件 | 内容 | 代码 |
|---|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md`、`MOLINK_CONSTRUCTION_PLAN_v0.1.md` | ARCH 总设计稿与施工计划 | 部分实现(见下各行) |
| `docs/CONTRACT_v0.2.md` | 模块契约 v0.2(用户 10-29"加") | **R4 已做(2026-11-18)**:`molink/manifest.py` 分发 v0.1 force_provider(v0.1 路径逐字保留)+ v0.2 三 kind(kind×policy 组合表;periodic_update 在 manifest.py 内新增校验,observer 惰性委托 `molink/observer/manifest_v02.py`,仍只锁 lagged+sidecar 一格) |
| `docs/MERGE_KOKKOS_PLAN.md` | 与 openmm_kokkos 融合,`MOLINKForce` | `projects/openmm-kokkos/src/MOLINKForce.{h,cpp}` |
| `docs/ABI_MODULE_LOADER_DESIGN.md` | 通用 C ABI 装载器 `abi.module` | `projects/openmm-kokkos/src/`(`KokkosForce.cpp`、`registerCuda.cpp` 等) |
| `docs/NEIGHBOR_LIST_DESIGN.md` | 借 OpenMM 邻居表给 C ABI 模块 | `projects/openmm-kokkos/src/backends/NeighborPairsCuda.h` |
| `docs/JAXPBSA_OBSERVER_DESIGN.md` | JAXPBSA observer + sidecar | `molink/observer/`(58 测试) |
| `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` + `docs/KERNELCRAFT_DESIGN_SUITE.md`(套件索引)→ `KERNELCRAFT_ARCHITECTURE_V0` / `SEMANTICS_V0` / `CONSTRUCTION_PLAN_V0` / `VERIFICATION_BENCHMARKS_V0` / `STEP_SPEC_V0` / `IR_MODEL_V0`;`docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md` | KERNELCRAFT RFC 与 V0 套件 | `compiler/kernelcraft/`:V1 的 `analysis/cost.py`、`lowering/{memory,templates}.py`、`binding_table.py` ABI 10 都在 |
| `physics/hamiltonianir/docs/PROJECT_DESIGN.md`、`semantics.md` | HamiltonianIR 设计与可执行契约 | `physics/hamiltonianir/src/`;plugins 无注册表 |
| `physics/hamiltonianir/docs/adr/ADR-006-observable-record-plugin.md`、`ADR-007-plugin-registry-and-retire.md` | 观测插件类别 `observable_record`;插件登记与退出(逐字段身份,不用 hash);均 2026-11-18 用户接受 | `physics/hamiltonianir/src/hamiltonianir/plugins/{schema,static_checks,oracle,registry}.py`;`molink/observer/admission.py` |

KERNELCRAFT 各批证据:`experiments/2026-11-1{3,4,5}_kernelcraft_*/RESULTS.md`。

## 2. 未实现的设计草稿(代码里没有;用户 2026-11-16"留着"——作为待做计划保留)

| 文件 | 内容 | 代码 |
|---|---|---|
| `docs/CONTRACT_v0.3_DRAFT.md` | 契约 v0.3 设备层字段 | 无 |
| `docs/CONTRACT_v0.3_ES_DRAFT.md`、`docs/OPENMM_ES_REQUIREMENTS.md` | openmm-ES 走 `periodic_update` 的契约补洞与需求 | 部分实现(2026-11-18 R1/R2/R4:`periodic_update` 校验 + 段循环/联合 checkpoint 运行时在 `molink/runtime/`,`molink run` 可执行;v0.3 草案的 `openmm` 顶层块 / `commit_lag_steps` / `context_owner` 等仍未实现) |
| `docs/RUNTIME_DESIGN.md` | 通用作业 runtime(段循环、联合 checkpoint) | **R1/R2/R4 已做(2026-11-18)**:`molink/runtime/`(提取不重写,出处与 sha256 见 `molink/runtime/EXTRACTION.md`);R3(observer 切 esc.v2)经用户 2026-11-18 决定**推迟**,observer 保留 socketpair;R5(openmm-ES 切换)待 openmm-ES 窗口 |
| `docs/JAX_MLP_DESIGN.md` | JAX MLP `force_provider` | 无 |
| `docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` | JAXPBSA 准入 → 运行 → 退出施工计划(TODO[H1]) | **H1-0…H1-6 全部完成(2026-11-18)**:HamiltonianIR `plugins/` 的 observable_record(ADR-006)与登记 / 退出(ADR-007),MOLINK `molink/observer/admission.py`;S4 端到端证据 `experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md` |

## 3. 当前的定位、论文、决策

| 文件 | 内容 |
|---|---|
| `docs/ADR_2026-11-16_THREE_LAYER_SPLIT.md` | 三层分工(方向 2026-11-17 用户确认;接口细节待定) |
| `docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md` | 项目定位与论文主线(2026-11-07 写,两层口径;2026-11-17 顶部加 v2 更新块,冲突处以 v2 为准) |
| `docs/PAPER_DRAFT_v2.md` | 论文草稿 v2(2026-11-17:三层叙事 + JAXPBSA 实测换血;ZCode) |
| `docs/HANDOFF_2026-11-18.md` | 当前在用的交接(通用 runtime 阶段 1:R1/R2/R4 + 统一入口,ZCode) |

## 4. 测试入口

molink `openmm_dev/bin/python -m pytest tests tests/observer tests/runtime`(191 passed,2026-11-18 H1-5 后:根 tests 96 + observer 63 + runtime 32;含协议回归、strict==local 逐位、崩溃重放、D4 背压上界、统一入口端到端);HamiltonianIR 在 `physics/hamiltonianir/` 里 `JAX_PLATFORMS=cpu … -m pytest -q -p no:cacheprovider`(282 passed,2026-11-18:原 244 + observable 28 + 登记 10);
KERNELCRAFT `openmm_8.6_dev/bin/python -m pytest compiler/kernelcraft/tests`(本次未跑)。

## 5. 并入的项目

`projects/openmm-kokkos/`(原仓 `/home/ruigengji/openmm_kokkos` 冻结)、`physics/hamiltonianir/`(原仓 `/home/ruigengji/HamiltonianIR` 冻结);说明 `projects/README.md`。

## 6. 待做(用户点名,未开工)

### 6.1 cuPotential 挂接(2026-11-17 立项)

NVIDIA cuPotential:https://github.com/NVIDIA/cuPotential(v0.3.5,early access)。

用户原话(2026-11-17):
- "我们 可以拿这个东西 来测项目和吸收技术"
- "1 和我们互补 2 正好认为 作为插件 可以做实验 他作为插件如何如何  然后（嗯 如何 解决 叫做不同版本兼容关系是加兼容层还是怎么搞 我没想好"
- "然后fulda 是的 我们181 183 是属于上古 不被驱动支持的东西了";"好了  fulda 是 新的驱动"
- "等等。。。 这个可以挂上钩"
- "我们这个项目挂到todo里面  然后之后我要干这个项目"

已核实(2026-11-17,本机命令):fulda RTX 5090 驱动 615.71.09(满足 ≥ R615);181 驱动 580.196.07(580xx 分支,达不到 R615);
`openmm_dev` 带 cudart 12.9,`openmm_8.6_dev` 带 CUDA 13 系 cuFFT(libcufft.so.12)、env 内无 libcudart。

外部资料【未核实:子 agent 读 NVIDIA 文档与 LICENSE 后转述,未逐字核对】:
- 它管 LJ / PME / bonded / 自定义径向势(Lepton 表达式 → NVRTC + nvJitLink 链进邻居遍历);KERNELCRAFT 管 CV 融合、不碰 LJ——两者互补。
- 自带 OpenMM 插件要 OpenMM 8.4 + Python 3.12 + CUDA 13.4;另有纯 C API `libcupo.so`(不透明句柄,调用方给 stream 和全部 device 内存,自建 cell list)。
- 力输出为 device int64 定点(2^32)、x/y/z 分平面、累加不清零;坐标 FP32;能量 FP64。
- 许可证:`libcupo.so` 与头文件为 NVIDIA 专有闭源(LICENSE-cupo.txt),禁止反编译(2.3);**未经 NVIDIA 书面许可不得公开 benchmark / 性能结果(2.12)**;OpenMM 插件源码为 Apache-2.0。

开工时要做的(未排序):挂接方式定稿;能否在 OpenMM 的 CUDA context 里跑;CUDA runtime 版本;替换 `NonbondedForce` 的准入(HamiltonianIR);论文用数前的 NVIDIA 许可。

#### 未确认(Claude 推断)
- 经 `abi.module` 写一层薄模块调 `libcupo`,可不依赖 OpenMM 8.4、不往生产环境装包——即"兼容层就是 abi.module"。未写代码、未验证。
- 它的力格式与 OpenMM CUDA 内部力缓冲区相同(凭记忆);走 `abi.module` 要转 float32,多一次转换、力降到 FP32。
- 物理项被它加速后,CV 开销占比上升,KERNELCRAFT 融合收益应更明显。未测。
