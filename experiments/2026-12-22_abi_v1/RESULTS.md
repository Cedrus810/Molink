# ABI v1：统一状态检查、能力自报、高精度力、维里与每原子能量（2026-12-22）

设计稿 `docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md`（S1–S4）。三点由本窗口按设计稿的建议定：主版本保持 1；virial 存 ∂E/∂h；定点力用 OpenMM 布局。用户 2026-12-22："然我们继续往下干"（没有逐项表态）。

## 做了什么

| 步 | 内容 | 代码 |
|---|---|---|
| S1 | `abi.h` 收进 4 个可选符号：`create_error`、`buffer_contract`、`capabilities`（新）、`check_status`（新） | `sdk/include/molink/abi.h`、`AbiToolSCuda.cpp`、`HostCalcMOLINKForceKernel.*` |
| S2 | `MOLINKForce.checkModuleStatuses(context)`；提交前检查自动调它，新模块不用登记、不用 tag，只查自己那个 Context。jax_mlp、KERNELCRAFT 模块已导出。按 tag 登记的旧检查保留给旧库 | `molink/runtime/commit_checks.py`、两个模块 |
| S3 | 力缓冲三选一：`forces`（float32）、`forces_f64`、`forces_fixed64`（int64，2^32 定点），模块按自己列的顺序优先 | `scatterTypedKernel` |
| S4 | `setReportVirial` / `setReportAtomEnergies`、`getModuleVirial` / `getModuleAtomEnergies`；`module_graph` 的 `report_virial` / `report_atom_energies`；HamiltonianIR 准入核对维里（盒矢量差分 + 对称性）与原子能量之和 | `MOLINKForce.*`、`oracle.py`、`molink/forces/admission.py` |

维里定义：分数坐标固定时的 ∂E/∂h，h 的行是盒矢量；柯西应力 = hᵀ(∂E/∂h)/V。

## 与设计稿不同的地方

1. **传给模块的版本号不变（0x00010000）**，次版本由模块自报 `abi_minor`。现有模块对版本号做严格相等比较，传 0x00010100 会让旧库全部拒载。
2. **没声明 `triclinic` 的旧模块照旧运行**，只有明确声明 false 才拒绝三斜盒。所以不需要 `allow_legacy_triclinic`。
3. **定点力写进模块自己的缓冲**（布局、行距同 OpenMM），再做整数相加，不直接写 OpenMM 主缓冲：模块按 system 序写力，OpenMM 内部会重排原子。整数相加没有舍入，结果与并发顺序无关，所以也不需要 `setDeterministicForces`。
4. `capabilities` 在 create 之前用空指针调用一次，因为力缓冲要在 create 时告诉模块。
5. **每原子能量没有做成下游模块可读的共享缓冲**；要传给下游，模块用现有的 `addModuleOutput` 另写一份。

## 验收

| 项 | 结果 | 证据 |
|---|---|---|
| V1 旧模块库 + 新插件 | 契约、边向量（306 / 2448 原子）ALL PASS；4 个 C++ 测试与旧构建相同 | `regress_old/`、`regress_plugin/` |
| V2 状态检查与隔离 | 探针注错、jax_mlp 溢出、KERNELCRAFT 设备错误：出错的 Context 被拦，另一个正常。登记的旧检查全部关掉后仍成立。`molink run` 遇错以 1 退出，停在上一个 checkpoint | `v1_20261222T084223/`、`regress_kc/`、`regress_cli/` |
| V3 三斜盒 | 声明 false 的模块在三斜盒上被点名拒绝；长方盒正常 | 同 v1 |
| V4 力精度（探针，三斜盒，200 粒子，对 numpy FP64） | float32 误差 1.9e-6；float64 与定点 2.3e-10 kJ/mol/nm，即 OpenMM 力缓冲的分辨率 2^-32。三种格式混用时，开并发、开异步与单 stream 逐位相同 | 同 v1 |
| V5 维里、每原子能量 | 对解析式 ≤ 3.1e-15；每原子能量之和与总能量一致；经 HamiltonianIR 准入，维里 6 个分量对差分残差 1.8e-7（限 0.04） | 同 v1、`regress_hir/` |
| V6 XML | 新开关能存读；不开时 XML 不变 | 同 v1 |
| 新模块库 | 契约、边向量、12-22 同源错接 ALL PASS；现有 pair_mlp 准入在新求值器下照常通过（没有重新登记） | `regress_jax/`、`extra_180.txt` |

单元测试：MOLINK 319、HamiltonianIR 294、KERNELCRAFT 468（2 skipped），全部通过（`tests/`）。

每步耗时（host-a 2080 Ti，两个共享边向量的 pair_mlp，306 原子，`bench_k01.txt`）：新 0.56 / 0.61 / 0.63，旧 0.60 / 0.67 / 0.59 ms/步。期间卡上有别的作业，噪声约 ±10%，没看到变慢，但不能排除百分之几的差别。

## 构建

插件 `projects/openmm-kokkos/build/df-20261222T083954`；`build/{jax_mlp,edge_builder,abi_v1_probe}-20261222v1`、`build/kc_module-abi16-20261222v1`。

## 边界

- 真实模块（jax_mlp、KERNELCRAFT、edge_builder）目前都只给 float32 力和能量；维里、每原子能量、高精度力只有探针实现。JAX 模型要给，需要改导出并重新导出模型。（同日已做：维里与每原子能量，`experiments/2026-12-22_virial/RESULTS.md`。）
- `cuda_graph_safe`、`multi_context_safe` 只能查询（`getModuleInfo`），还没有代码据此做决定。
- `module_graph` 的周期实例要走 H2 准入时，builder 得自带一个零参数 NonbondedForce（同 jax_mlp 入口），否则准入用的 System 不是周期的。
- host-b（5090）没跑；DPA4 / MACE 没用新构建重跑。
