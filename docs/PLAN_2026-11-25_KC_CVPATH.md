# 计划：KERNELCRAFT 连 cvpath 一起算（评估；2026-11-25，kasuga 窗口 molink-7a）

> **状态：Claude 起草，待用户审；没写代码。**
> 用户 2026-11-25："1 给做了 。。。然后 2 也可以做了"（1 = 二面角模块接 PTP1B 真实作业）。
> openmm-ES 回复：P2 里的二面角是 cvpath 的输入，拆不出去（见 §1）。
> 我问"要我写一份计划，评估让 KERNELCRAFT 连 cvpath 一起算吗？"，用户答"keyi"。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§3 | 为什么二面角单独拆不出去；要补哪些东西；收益上限 |
| openmm-ES `docs/physics_contract.md` §1.6 | cvpath 的数学定义（D_i 里 c_j 平方，减 D_min），ost 的限制 |
| `experiments/2026-11-23_md2_torsion/RESULTS.md` §0、§2c | KERNELCRAFT 二面角算子怎么做的；与 ost 0.8.16 的差距 |

## 1. 事实

本窗口读过的：
- **P2 配置**（openmm-ES `experiments/2026-11-25_ptp1b_production/p2/cfg_nfs/closed_s1.yaml`）：
  - CV：dwpd、rwpd，6 个二面角、12 个 trig、2 个 Q266 χ，另有 spdfg（cvpath，component s）、zpdfg（component z）。两条 cvpath 的参数都是 p180psi、d181psi、f182phi、g183psi，共用同一组 frames，λ = 11.27，系数都是 1。
  - 偏置：
    - op：OPES，(dwpd, rwpd)，218 × 316 格点，pace 500；
    - os：OPES，spdfg，1342 格点，pace 1000；
    - wall：dwpd 上墙；
    - zwall：zpdfg 上墙，κ = 100，at = 5.0，exp = 2。
  - 运行：sidecar composite，`molink_async: true`，mixed。
  - 12 个 trig、2 个 χ、d181phi、f182psi 在 P2 里不进任何偏置。
- **cvpath 的定义**（openmm-ES `docs/physics_contract.md` §1.6）：
  - D_i = Σ_j (c_j · wrap(x_j − f_ij))²；
  - s = Σ i·e^{−λD_i} / Σ e^{−λD_i}；
  - z = −(1/λ) ln Σ e^{−λD_i}，计算时先减去 D_min；
  - ost 的限制：每个模块 ≤ 8 个参数、≤ 64 帧、≤ 8 条路径。
- **KERNELCRAFT 现状**（`compiler/kernelcraft/api/operators_registry.py`）：
  - 每个 CV 算子都把一个静态偏置焊在一起，比如 `cv_torsion_bias` = φ 或 c·cos / sin 加谐振偏置，k 和 at 可以绑全局参数。
  - 没有"CV 的 CV"（派生 CV 之间的数据流），没有查表偏置（OPES 格点），没有墙。共享项（CSE）只能在同类算子之间共用二面角这样的中间量。
  - KERNELCRAFT 的 MOLINK 模块（`molink_module/kc_molink_module.cu`）只读 globals，**不读 MOLINK 的表**。
- **M-B 不让模块之间互读 CV**（`docs/MULTI_MODULE_FORCE_DESIGN.md` §2 不做）。所以要搬，就得把"二面角 → cvpath → 偏置"整条一起搬进同一个模块。

openmm-ES 告知、本窗口未核实：
- composite 作业 nsys（5090，同步，中位数步；openmm-ES `experiments/2026-11-25_ptp1b_job_async/RESULTS.md`）：os 表那条 MOLINK 链有 3 个 kernel，跨 20.5 µs。每步合计 geomBias 3 × 10.0 µs，gather 每次约 4.4 µs，scatter 每次约 1.9 µs。
- P2 的 Force 由 openmm-ES `src/om_sampling/runtime/molink_force.py` 建；每条路径一个 MOLINKForce，挂一个模块、一张表。
- **（2026-11-25 补充，openmm-es-b2 读代码核实，本窗口未核实）P2 一共 3 个 MOLINKForce**：
  - PathAMolink：dwpd 墙 + zwall，算 dwpd、zpdfg，以及 zpdfg 依赖的 4 个二面角；
  - op 表：dwpd、rwpd；
  - os 表：spdfg，以及它依赖的 4 个二面角。
  - 所以 4 个二面角加 cvpath 每步算两遍，dwpd 也算两遍。
  - 11-25 的 nsys 是 P2 之前的 composite（只有 dwpd 墙，没有 zwall）；P2 的 nsys 还没测。
- 不进偏置的 CV（12 个 trig、2 个 χ、d181phi、f182psi）ost 不算：模块只收 `static_cvs(biases)`，加上表 CV 和它们依赖的 CV（openmm-ES `molink_force.py:518-538`、`_table_module_cvs`）。它们只在每 500 步一次的读数里由 TorchScript 算。

## 2. 要做的事（选项 B 的展开）

### 选项

| 选项 | 内容 | 工作量 |
|---|---|---|
| A 不做 | 二面角在 P2 里留在 ost | 0 |
| **B 一个融合算子** | 新算子 `cv_cvpath_bias`：一个算子里含 K 个参数二面角（每个 4 个原子）→ D_i → s 或 z → 偏置，链式求导回原子。不做通用的"CV 的 CV" | 中 |
| C 通用派生 CV | KERNELCRAFT IR 加派生 CV 数据流（trig / cvpath / combine 作为节点，算子之间传 CV 值和梯度） | 大；是 KERNELCRAFT 架构改动 |

### 选项 B 要补的东西

1. **算子 `cv_cvpath_bias`**：
   - 参数：args（每个参数一组 4 个原子，先只支持 torsion 作参数）、frames（K × M）、coefficients、λ、component s 或 z；
   - 数学照 §1.6，包括减 D_min 和周期差全折回；
   - oracle 用复数步长（沿用 11-23 的写法），并对 openmm-ES 的 numpy / TorchForce 参照对拍。
2. **偏置类型**：
   - os 要查表偏置：1D OPES 格点，插值方式、越界行为必须与 ost_geom_bias 的表偏置逐项一致（**没读过 ost 的表偏置代码**，开工前要读）；
   - zwall 要上墙 κ(x − at)^exp。
   - KERNELCRAFT 现在只有谐振。
3. **KERNELCRAFT 模块读 MOLINK 表**：create JSON 里的 tables 绑进计划；Sidecar 每 1000 步 `setTableValues` 后，下一次力评估就要用新表。
4. **openmm-ES 侧**：
   - os（以及 zwall）的 Force 改挂 KERNELCRAFT 模块；
   - 他们的读数（`_BiasReadout`）如果读模块的 `cv_out`，KERNELCRAFT 模块也得输出同样的 CV。
   - 这部分归他们改，等用户点头。
5. **验收**：
   - 单点：能量、力对 ost 0.8.19 在舍入内，判据同 M-D 第一段；
   - 续跑：开 / 关逐位相同，异步开；
   - 计时：P2 作业整步，同一构建同一机器配对。

## 3. 收益上限（推算，没测）

- KERNELCRAFT 能替换的只有 os 那条链里的 geomBias（约 10 µs/步）。zwall 如果和 os 在同一个模块里，也包括它那部分。gather / scatter 两边都要付。
- 参照 11-23 §2c：20 个 CV 时，KERNELCRAFT 融合比 ost 0.8.16 每步少约 3 µs（+9.3 对 +12.1），ost 到 0.8.19 差距可能更小。
- 所以 P2 上每步大概能省 **几 µs，占整步（约 300 µs）的 1–2 %**。
- 比较：
  - M-B 合并 Force，openmm-ES 粗估约 10 µs；
  - 边界开销约 48.6 µs/步，openmm-ES 那边在查。
  - 这两条都比本项大。

## 4. 建议

- **先不做 B**：收益上限 1–2 %，要补算子、两种偏置、模块读表，还要 openmm-ES 改建 Force 的代码。性价比低于 M-B 合并和边界开销。
- 如果要做，先做第 0 步，便宜，只要几分钟：
  - 让 openmm-ES 把 P2 里 os（和 zwall）那条链的 geomBias 时间单独报出来（他们已有 nsys 数据），先定下收益上限；
  - 同时我读 ost 的表偏置代码，估一下 2–3 项的工作量。
  - 上限低于 5 µs/步就停。
- C（通用派生 CV）只有在 KERNELCRAFT 要全面替代 ost 时才值得做，另立项。

## 未确认（Claude 推断）

- "收益上限 1–2 %"：由 openmm-ES 报的 os 链 geomBias 约 10 µs 和 11-23 的相对差距推算，没测 cvpath 本身的耗时。
- ost 表偏置的插值方式和越界行为，没读。
- 二面角和 cvpath 在两个 Force 里各算一遍（见 §1 补充）：这类重复靠 M4（一个模块带多张表加墙、CV 只算一次）能消掉，KERNELCRAFT 替换消不掉，因为 M-B 下模块之间不能互读。这条更支持先做 M4，而不是本计划。没测重复的那份占多少。
