# MOLINK 后续施工清单（2026-12-03）

先修两条续跑路径，再实现 KERNELCRAFT 的二面角共享计算，并选一个实际偏置作业做整作业对照。HamiltonianIR 的力模块合同可以并行制定。cuEquivariance 导出、正式接入和整模计时已于 12 月 4 日完成（MACE-OFF24 medium，fulda 5090：cueq 1.914 ms/步），剩余事项见 [12 月 4 日交接](HANDOFF_2026-12-04.md)"下一轮可做的事"。 [路线 B 设计](DESIGN_2026-12-03_CUEQ_ROUTE_B.md)

## 1. 续跑正确性

> **2026-12-07 已修**（两项都按下文做法；旧代码上复现、新代码回归通过；未提交）：见 [`experiments/2026-12-07_resume_fixes/RESULTS.md`](../experiments/2026-12-07_resume_fixes/RESULTS.md)。

### 共享 runtime 的 `resume_from`

回退到较旧恢复点时，`SegmentRunner._start()` 先删较新快照并覆盖 `state.json`。若旧恢复点引用的 Sidecar 表缺失，加载报错，原来的恢复点也已丢失。12 月 3 日复核时，源码仍是这个顺序。 [故障记录](HANDOFF_2026-11-30.md) · [段循环](../molink/runtime/segment.py) · [Sidecar 恢复](../molink/runtime/sidecar_runner.py)

先校验目标状态、身份、OpenMM checkpoint 及步数，并读取 Sidecar 引用的数组。验证通过后再切换恢复点、截断输出并清理较新快照。回归覆盖旧 `.npz` 缺失和损坏、旧 `.chk` 无法加载，以及旧 JSON 和新版数组格式的正常回退。注入错误后，从原有较新恢复点再跑一次，确认状态和输出仍可用。

### `molink run` 的 `force_provider`

CLI 每段覆盖同一个 `checkpoint.chk`，随后才发布 `state.json`。两次写入之间中断，旧步数会指向新 checkpoint。恢复后 CLI 使用 JSON 步数推进并标记输出。 [CLI 入口](../molink/cli.py) · [现有 CLI 回归](../tests/test_run.py)

本轮用公开 CLI 在临时目录运行 `demo_harmonic`，平台为 OpenMM Reference，步长 0.002 ps，报告间隔 50 步。

1. 先跑到第 50 步，再续到第 100 步。在第 100 步的 `checkpoint.chk` 替换后，对发布 `state.json` 的 `os.replace` 注入一次 `OSError`。
2. 确认 `state.json` 仍记录第 50 步。撤掉注入后，再次运行 `--resume --total-steps 100`。
3. 恢复作业的 CSV 最后一行标记 `100`，时间为 `0.300000 ps`，能量与连续作业第 150 步逐项相同。连续作业第 100 步的时间是 `0.200000 ps`。

复用按步编号的 checkpoint 写入方式，由最后发布的状态文件指向完整 checkpoint。恢复后先核对 Context 步数，再截断 CSV。兼容步数一致的旧版单文件 checkpoint，并对错配给出明确诊断。用故障注入验证中断后再次恢复，步数、时间和能量均与连续作业一致。 [共享 checkpoint 写入](../molink/runtime/segment.py)

## 2. KERNELCRAFT 共享计算与实际偏置

宿主 `abi.module` 接线、融合发射、后端三方选择，以及二面角和 sin/cos 算子已有实现和实测。当前 CSE 结果只写进 `explain`。示例有 20 次二面角请求、8 个唯一项，执行计划仍计算 20 次。 [宿主与算子记录](KERNELCRAFT_OPENMM_SEAM_DESIGN.md) · [计划生成](../compiler/kernelcraft/runtime/force_region.py)

1. **实现 torsion CSE lowering。**（**2026-12-08 已做，默认关闭**：共享模板 ABI 13，结果对；2080 Ti 上小规模（C2）比 batch 慢、成员上百后快 2.4 倍以上，自动选择要接 cost model；见 [`experiments/2026-12-08_kc_torsion_cse/RESULTS.md`](../experiments/2026-12-08_kc_torsion_cse/RESULTS.md)。） 让共享几何计算在计划里只求值一次，供各 sin/cos 和偏置消费者使用，保留各自的参数、求导和力累加。验收时检查实际计划中的求值次数，对拍逐项能量、总力和改参后的结果。
2. **选一个实际作业接入可更新表偏置。** 明确插值、周期和越界语义，复用宿主表更新接口，验收新表何时生效、续跑能否恢复相同表和偏置状态。首个作业采用融合、不融合、OpenMM 原生三臂都能等价表达的配置。P2 `cvpath` 的评估估计收益约占整步 1–2%，尚无实测。RMSD、path、复杂接触和水合按实际作业瓶颈逐项接入。 [cvpath 评估](PLAN_2026-11-25_KC_CVPATH.md)
3. **补宿主边界。**（**2026-12-09 已做**：ABI 14，模块支持 OpenMM 约化三斜盒，真 OpenMM 对拍 PASS；设备守卫标志放映射内存，下一次评估报错 + 提交前检查 `molink_kc_check_device_error`；正常路径 +1.1 µs/步（64 原子最坏情形，180）；见 [`experiments/2026-12-09_kc_host_boundary/RESULTS.md`](../experiments/2026-12-09_kc_host_boundary/RESULTS.md)。） 当前模块只支持正交盒，设备端错误状态也还需要传回。三斜盒支持需对拍周期最小镜像和能量、力。设备错误回传需覆盖算子失败输入，并测量正常路径的额外开销。 [宿主源码](../compiler/kernelcraft/molink_module/kc_molink_module.cu) · [已记录的实现边界](PAPER_DRAFT_v5.md)

## 3. HamiltonianIR 力模块准入

> **2026-12-07 首例已做**（ADR-008，用户答"可以做起来"）：pair_mlp、DPA4 两例走通准入、登记、运行前核对、改实例拒跑；容差策略 v3 按两例两卡（2080 Ti、5090）校准。见 [`experiments/2026-12-07_h2_force_admission/RESULTS.md`](../experiments/2026-12-07_h2_force_admission/RESULTS.md)。

JAXPBSA observer 已走通登记、运行、退出和退出后拒跑。力模块入口目前通过 manifest 校验后直接 `attach`，仍缺力模块的声明和运行前核对。 [Observer 准入](../molink/observer/admission.py) · [力模块接入](../molink/forces/__init__.py) · [论文 H2](PAPER_DRAFT_v5.md)

- 先选一个现有力模块定义最小合同，覆盖能量和力的单位与容差、坐标及周期边界、能量零点，以及该模块作为附加项或替换项时与其余力项的关系。
- 复用现有登记和退出机制，将登记对象绑定到实际加载的 builder、模型及配置。在 CLI 和 Python 入口验证登记后可运行、身份变化时拒跑、退出后拒跑，以及既有力模块按原合同继续运行。
- 补 observer 登记入口与运行入口的身份核对。保留当前实例显式选择准入的行为。

## 4. 共享 runtime 和 JAX 底座收尾

- **R5。** openmm-ES 已调用共享 runtime。剩余工作是清理转发层，给 Sidecar 和多 walker 显式传 worker 配置，明确 method 的 `aux`、`metric` 读数需求，然后做 TorchForce 和 MOLINK 双后端崩溃恢复回归，核对完整作业输出、strict/async 和已有 checkpoint。 [R5 接口记录](RUNTIME_DESIGN.md) · [openmm-ES V1.1](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md)
- **JAX 边容量溢出。**（**2026-12-08 已修**：提交前检查，负对照与计时见 [`experiments/2026-12-08_jax_overflow/RESULTS.md`](../experiments/2026-12-08_jax_overflow/RESULTS.md)；2080 Ti 性能差距那半句未做。） DPA4 边压实和延迟报错已有实现。异步回读允许报错前一两步使用截断的边。长跑前应防止受影响的输出和 checkpoint 被提交为有效结果。用小容量负对照覆盖报告边界和作业最后一步，并量化正常容量路径的开销。2080 Ti 上的性能差距先用同卡、同协议对照和 profiling 定位，再决定是否改 kernel。 [容量检查](../sdk/modules/jax_mlp/jax_mlp_module.cpp) · [边压实负对照](../experiments/2026-11-25_jaxmlp_base/RESULTS.md) · [5090 计时](../experiments/2026-11-25_jaxmlp_fulda/RESULTS.md)

## 5. 联合验收和论文证据

| 事项 | 下一步 |
|---|---|
| B6 分段表更新 | 固定支持 B6 的构建，核对部分更新边界、多表、多 Context、异步生效和恢复，再测完整作业成本。B6 独立测试和此前 50 ns 作业的构建按各自记录引用。 [B6 实验](../experiments/2026-11-27_boundary_binary/RESULTS.md) |
| 单 `MOLINKForce` composite | MOLINK 的 `addModule` 已有真实双模块对拍。openmm-ES 侧完成多分量接线后，比对能量、力、分量更新、续跑和完整作业墙钟。 [底层接口](MULTI_MODULE_FORCE_DESIGN.md) · [应用侧计划](../../openmm-ES/docs/ROADMAP_v2_2026-11-29.md) |
| JAX 势与 KERNELCRAFT 同 Context 示例 | 已验证接线、force group、改参与 checkpoint 读回。A3 用相同 checkpoint 和相同历史的重复续跑估计噪声。A4 在多个独立 Context 间交错运行，相同配置的 JAX-only Context 已观察到约 22 µs/步差异。 [A3/A4 结果](../experiments/2026-11-27_jax_kc_combo/RESULTS.md) |
| KERNELCRAFT 完整采样作业（论文 TODO[2c]） | 固定体系、初态、CV、bias、更新和 checkpoint 频率，交错比较融合、不融合、OpenMM 原生。用三臂对拍确认等价，分别报告计划编译、启动、积分循环和作业总墙钟。 [整作业验收](HANDOFF_2026-11-30.md) |

cuPotential、自动资源调度、原生 CUDA Graph 和 v0.3 契约扩张保留在后续。 [项目索引](INDEX.md)
