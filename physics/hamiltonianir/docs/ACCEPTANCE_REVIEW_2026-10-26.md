# HamiltonianIR 独立验收（2026-10-26）

结论：**不通过当前“M0–M4 + 基础设施全部完成”的整体声明。** 基础单点算例与常规回归有实质交付，但独立边界探针复现了 5 项 P1 正确性/验门缺陷、3 项 P2 功能或数值边界缺陷，以及 1 项 P2 测试环境识别缺陷。应先关闭这些缺陷，再重新验收；本轮不支持进入 M5 优化。

验收依据为 `docs/semantics.md` 的现行语义契约、研究计划 Gate 和 `docs/HANDOFF.md` 的具体声明。没有修改实现、容差或旧证据，没有安装依赖或创建 Git 仓库。执行已有测试会产生正常的测试缓存及 JAX 缓存写入。

## 复跑与证据

- 原始全量命令：`/home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest -q`。
- 结果：**145 passed, 1 failed，退出码 1，pytest 报告 190.55 s**。失败为 `test_parity_on_platform[CUDA]`，初始化报 `CUDA_ERROR_NO_DEVICE (100)`；不能把它称为 CUDA 数值 parity 失败，也不能记为 GPU 验收通过。CPU/Reference 与其他常规测试通过。
- Schema 导出：`scripts/export_schema.py --check` → `schema export in sync`，退出码 0。
- 历史证据 SHA-256 校验：summary 的 16 项、M0 manifest 的 8 项、infra manifest 的 4 项均匹配（集合有重叠）。这证明文件完整性，不证明结论充分。
- 独立探针命令：`/home/ruigengji/miniforge3/envs/openmm_dev/bin/python -u evidence/acceptance-2026-10-26/probe_acceptance.py`。脚本只写自己的验收目录，使用临时缓存，强制 JAX CPU。脚本退出码 0 表示探针完成，不表示项目通过。
- 机器可读观测：`evidence/acceptance-2026-10-26/probe_results.json`；完整探针输出：同目录 `probes.log`；基线输出摘录：`baseline.log`；schema 输出：`schema_check.log`。

## 阻塞项

### A1 · P1 · JIT 将端点能量插值误实现为参数插值

位置：`src/hamiltonianir/backends/jax/adapter.py:291`。

契约要求 `U(q,λ)=(1−λ)U_A(q)+λU_B(q)`，当前编译路径先混合 k/r0/σ/ε 再求能量。仅在能量对被改参数线性的特殊算例上两者相等，现有随机生成器只改变 LJ ε，掩盖了问题。

合法双原子 harmonic 模型：r=0.25 nm；A=(k=100,r0=0.1)，B=(k=400,r0=0.3)，λ=0.5。NumPy 能量 **1.625**，JIT **0.625 kJ/mol**；粒子 A 的 x 力分别约 **−5 与 +25 kJ/mol/nm**。这不是容差问题。观测键：`jit_interpolates_parameters_instead_of_energies`。

关闭条件：JIT 分别执行两个端点后混合能量/力；覆盖变化的 r0、σ、多个参数同时变化及内部 λ，核对能量、力和 λ 导数。同步审查测试与证据脚本中相同的参数混合式，避免 oracle 再次同错。

### A2 · P1 · 模型指纹漏电荷与盒，JIT 跨模型串用编译闭包

位置：`src/hamiltonianir/passes/framework.py:70`、`src/hamiltonianir/mir/graph.py:71`、`src/hamiltonianir/backends/jax/cache.py:160`。

`system_fingerprint` 仅哈希 MIR 导出，导出未包含粒子电荷、边界模式及盒长；这些值却被 JAX 闭包捕获。只改电荷或盒长得到同一指纹，而参考能量分别为 −173.66932、−347.33864、−115.7795467。

实际顺序编译的电荷探针：第一体系能量 **−555.741824**；将 A 电荷从 1e 改为 2e 后，JIT 仍返回 **−555.741824**，参考值为 **−1111.483648 kJ/mol**。影响进程缓存、可能恢复的持久 artifact、autotuner 和 pass provenance。观测键：`fingerprint_omits_charges_and_box`、`jit_cache_reuses_wrong_charge_model`。

关闭条件：缓存身份覆盖全部被捕获的物理/执行常量与配置；对电荷、盒、边界、粒子映射等分别做身份敏感性和顺序复用测试。修复后必须隔离/失效旧缓存，不能继续认可旧 key。

### A3 · P1 · 梯度验证规则将 NaN 残差判为 pass

位置：`src/hamiltonianir/validation/rules.py:102`、`:148`。

规则仅以 `residual >= threshold` 收集失败；NaN 比较为 false。通过公开的 interpreter 注入接口，保持正确能量、将逐项与总力改为 NaN，`force_gradient_consistency` 返回 **pass**，其逐项和总残差均非有限。观测键：`nan_forces_marked_pass`。这是规则自身的误放行；不声称默认的全部规则同时放行，因为平移规则可能另行报错。

关闭条件：显式拒绝非有限的输入、后端观测、FD 结果和残差；两类梯度规则及报告/JSON 导出均需覆盖 NaN/±Inf。不能仅依靠另一条规则偶然检出。

### A4 · P1 · pass 数值门未检查 dU/dλ

位置：`src/hamiltonianir/passes/framework.py:120`。

构造一个交换 A/B 端点的破坏性 pass。在 λ=0.5，能量和力逐位相等，但 dU/dλ 从 **+6.75 变成 −6.75**；`run()` 仍返回 `applied=true`、`semantic_equivalence=bitwise_identical`。观测键：`pass_gate_ignores_lambda_derivative`。

关闭条件：把所承诺的全部观测（含逐项结果、λ 导数）纳入门；端点及内部 λ 有明确验证范围。单个坐标、单个 λ 的相等不能升级为对全域语义等价的证明；provenance 应区分结构证明与有限数值见证。

### A5 · P1 · autotuner 缓存命中跳过当前状态的正确性门

位置：`src/hamiltonianir/runtime/autotuner.py:188`。

同一个真实 `jax/jit` 候选在 A1 模型 λ=0 时过门并缓存；随后以 λ=0.5 调用，直接返回缓存中的 `ok` 并继续选择它。同一候选在 λ=0.5 的独立新决策则 **rejected_by_gate 并回退**。观测键：`autotuner_cached_gate_bypasses_new_lambda`。

关闭条件：可复用性能选择，但必须定义并验证其正确性有效范围；当前坐标/λ/可用性变化时重新验门或提供覆盖它们的验证证书。修复 A1 本身不能替代修复此门的复用规则。

## 其他已复现缺陷

### A6 · P2 · λ 端点处梯度检查越界

位置：`src/hamiltonianir/validation/rules.py:142`、`src/hamiltonianir/derivatives/finitediff.py:58`。

合法 λ=0 被中心差分采样到 −6.055454e−6，抛出 `HI-SEM-003`，没有完成检查。λ=1 存在对称的上界越界路径（代码可见；本轮脚本在第一个异常处记录，未独立执行第二端点）。观测键：`lambda_endpoint_validation`。应使用受界差分或线性端点恒等式，并分别验收两个端点。

### A7 · P2 · 合法 term 名包含 @ 导致 MIR 执行失败

位置：`src/hamiltonianir/mir/execute.py:45`。

名称 `coul@custom` 被 schema 接受，参考解释器正常求值，但执行器把任何包含 @ 的 term 当成 λ 端点跳过，累加时 `KeyError`。观测键：`mir_at_in_term_name`。应通过图中的显式角色/依赖识别端点，不解析用户名称的字符。

### A8 · P2 · harmonic 溢出未按内核承诺拒绝

位置：`src/hamiltonianir/backends/numpy_ref/kernels.py:51`。

有限参数 k=1e308、有限坐标 r=2 nm 被接受；内核只检查单位方向向量，最终返回非有限能量和力，没有抛 `HI-EVL-002`。观测键：`harmonic_overflow_returns_nonfinite`。应检查能量、导数、散射后力及总累加结果的有限性，或在明确的参数域拒绝输入；不能仅输出运行时 warning。

### A9 · P2 · 平台注册被误当作设备可用

位置：`tests/cross_backend/test_openmm_platforms.py:15`。

OpenMM 在当前环境注册 CUDA 插件，但本次执行无可用 CUDA 设备。全量套件因此报 1 fail。应区分插件存在、Context 初始化可用和数值 parity；非 GPU 配置可显式 skip 设备缺失并记录原因，GPU 验收配置必须要求真实运行，不能用宽泛异常捕获隐藏数值错误。此问题不解释 A1–A8。

## Gate 判断和下一轮验收

| 范围 | 本轮判断 |
|---|---|
| Schema 导出与旧证据完整性 | 通过该项检查 |
| 原有常规回归、CPU/Reference parity | 本机对应测试通过；覆盖范围有限 |
| M0/M2 验证与异常数值边界 | A3/A6/A8 未关闭，不能整体通过 |
| M3 pass 门及 MIR 执行 | A4/A7 未关闭，不能整体通过 |
| M4/JIT/编译缓存 | A1/A2 未关闭，不能整体通过 |
| Autotuner 正确性门 | A5 未关闭，不能整体通过 |
| CUDA/GPU、性能收益、生产 MD | 本轮未验收；无可用 CUDA 设备、无公平规模性能或轨迹统计证据 |

建议修复顺序：**A1/A2 → A3/A4/A5 → A6/A7/A8/A9**。修复应带针对性的回归，保留本轮失败证据；重新运行全量套件、这些独立探针及受影响的证据生成。下一轮才决定各 Gate 是否通过。README 的 M0-under-construction 状态、HANDOFF 前段已知限制与后加基础设施段也需统一；文档整理不能代替正确性修复。
