# 声明式体系组合、自动调度与多模型复用设计稿

> **状态：D1–D5 已实施（2026-12-22）**，结果见 `experiments/2026-12-22_compose/RESULTS.md`，用法见 `molink/compose/__init__.py`。与原稿不同的地方：observer 不在 `molink.compose` 里接；没有导出产物缓存键；是否并发、是否共享按实测轮间波动判断，不用 3% 阈值；`molink/ir.py`、`scheduler.py` 保留不动。
>
> 原状态：接续 `docs/MODULE_DATAFLOW_DESIGN.md`（P3.1–P3.3、P3.6–P3.10）与 `experiments/2026-12-16_shared_edges/RESULTS.md`（P4.1/P4.3/P4.4），覆盖原清单里的**自动决策、P4.5 不同 cutoff 共享、P4 通用化、SidecarRunner 事件调度与顶层编排打通**。

## 必读

| 文件 | 为什么读 |
|---|---|
| `docs/MODULE_DATAFLOW_DESIGN.md` §2–§9 | `MOLINKForce` 共享缓冲、依赖图、并发 stream 与 `molink_module_buffer_contract` |
| `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` | 底座 TODO：P0.3（SidecarRunner）、P3.4/P3.5、P4 通用化、P4.5 不同 cutoff 共享 |
| `experiments/2026-12-16_shared_edges/RESULTS.md` §6–§8 | 实测结论：重模型（DPA4/MACE）并发后共享边收益极小，轻模型大体系共享+并发省 26%–49% |
| `experiments/2026-12-16_kc_p2/RESULTS.md` | KERNELCRAFT ABI 16 标定现状：组 CV 绝对预测差两数量级、`kernelcraft_region` 未接标定 |
| `molink/ir.py`、`molink/scheduler.py`、`molink/legality.py` | 10 月早期顶层调度骨架（当前未接入真实 `MOLINKForce` / `SegmentRunner`） |
| `molink/forces/entries/module_graph.py` | 当前手工拼装 `MOLINKForce` 模块图的入口 |

---

## 1. 要解决的问题

1. **顶层编排与底层执行“两张皮”**：
   - `molink/ir.py` / `scheduler.py` 停留在早期纯 Python 模拟；而真正可用的 `MOLINKForce` 数据流、`KERNELCRAFT` 力区域、`HamiltonianIR` 准入与 `SegmentRunner` 之间目前靠手写 Python 脚本或零散的 `module_graph` JSON 粘合。
2. **共享与并发靠人猜，容易反向优化**：
   - 12-16 实测已证明：**没有放之四海而皆准的开关**。重模型（DPA4/MACE）开并发后共享边表几乎无收益（甚至引入同步依赖），而轻模型大体系（`pair_mlp` 2448 原子）共享边向量 + 并发能省 49%；KERNELCRAFT 二面角 CSE 在 20 成员时更慢、上百成员时快 2.4 倍。基底需要根据实测特征自动决策，并输出可审计的决策理由。
3. **不同 cutoff 的多模型无法共享边表（P4.5）**：
   - 现行 `edge_builder` + 语义契约要求生产者与消费者 `rcut_nm` 严格相等。实际混合势（如短程 ML 势 0.45 nm + 长程/另一 ML 势 0.60 nm）无法复用同一次邻居筛边。
4. **ML 模块接入仍偏特例化（P4 剩余项）**：
   - MACE 适配器仍停留在实验目录；cuEquivariance（路线 B）的 custom-call 预加载与环境变量检查尚未抽象为通用的厂商算子加载接口。
5. **运行时事件调度尚未全覆盖**：
   - `molink.runtime.events` 已接入 `molink run` 和 `SegmentRunner`，但 `SidecarRunner` 尚未接入（P0.3 遗留）。

---

## 2. 边界与不做

- **做**：
  - 定义声明式组合入口 `molink.compose`（打通 `HamiltonianIR` 静态核对 → 跨模块优化与自动调度 → `MOLINKForce` / `KERNELCRAFT` 落盘 → `SegmentRunner` / `SidecarRunner` 运行）；
  - 设计自动决策器（共享 vs 各自筛边、串行 vs 并发 stream、KERNELCRAFT 组 CV 标定接入）；
  - 设计不同 cutoff 的共享边表契约（P4.5）；
  - 抽象通用厂商 custom-call 插件加载与 MACE SDK 归位。
- **不做**：
  - 不在 MOLINK 里定义增强采样 CV 语法或采样算法（归 openmm-ES）；
  - 不做 P4.2（共享径向基等更重特征）：12-16 实测边向量在重模型上仅省 1.5%–3.2%，径向基耦合模型结构且收益更小，暂不立项；
  - 不强行把 `molink/ir.py` 做成通用编译器 IR——只保留足以描述“模块级数据流 + 执行策略 + 合法性检查”的轻量编排 IR。

---

## 3. 设计

### 3.1 四阶段组合管线（`molink.compose`）

上层作业（CLI、openmm-ES、H-DEX 或独立脚本）提供一份声明式组合配置 `CompositionSpec`（YAML/JSON）：

```yaml
molink_compose: 1
system: system.xml
execution:
  platform: CUDA
  precision: mixed
  concurrency: auto          # auto | true | false
  edge_sharing: auto         # auto | none | edges | vectors
  plan_cache: true
components:
  - id: ml_short
    kind: force_provider
    manifest: molink/forces/manifests/jax_mlp.yaml
    instance: { model_dir: models/pair_a, rcut_nm: 0.45, ... }
  - id: ml_long
    kind: force_provider
    manifest: molink/forces/manifests/jax_mlp.yaml
    instance: { model_dir: models/dpa4_b, rcut_nm: 0.60, ... }
  - id: kc_bias
    kind: force_provider
    manifest: molink/forces/manifests/kernelcraft_region.yaml
    instance: { spec: region.json, cse: auto, memory: arena }
  - id: obs_pbsa
    kind: observer
    manifest: molink/observer/manifests/jaxpbsa.yaml
    instance: { ... }
schedule:
  report: { every: 100 }
  update: { every: 500 }
  save:   { every: 5000 }
```

编译与构建分四个阶段，全部产物可序列化为 `ExecutionPlan`（带 `explain` 理由与配置指纹）：

1. **阶段 1：静态语义与契约校验（HamiltonianIR 联动）**
   - 校验所有组件 manifest、H1/H2 准入登记与实例身份；
   - **静态核对共享缓冲契约**：在建 Context 之前，把每个模块声明的 `buffer_contract` 交给 `HamiltonianIR` 静态比对（补齐 `MODULE_DATAFLOW_DESIGN.md` §9 的最后一句），提前拦截 cutoff、周期性、原子集合、单位和能量零点冲突；
   - **实时 System 一致性核对**：支持对现场构建的 `openmm.System` 做轻量指纹（原子数、盒类型、力组占用）核对，不再仅依赖磁盘上的登记 System 文件。
2. **阶段 2：跨模块复用改写（含 P4.5 不同 cutoff 共享）**
   - 识别可合入同一 `MOLINKForce` 的 `abi.module` 组件；
   - 根据策略决定是否插入 `edge_builder` 生产者节点，将多个独立 ML 模型改写为 `Producer -> Consumers` DAG。
3. **阶段 3：基于标定的自动调度决策**
   - 为每个组件/子图选择：`edge_sharing`（`none` / `edges` / `vectors`）、`concurrent_modules`（`false` / `true`）、KERNELCRAFT `cse` 与融合划分。
4. **阶段 4：落盘与运行期接线**
   - 生成实际 `MOLINKForce` / `System`、登记统一 `commit_checks`（见 ABI v1 设计稿），并将 `schedule` 统一交给 `SegmentRunner` / `SidecarRunner` / `molink run`。

---

### 3.2 自动执行决策器（共享与并发）

基于 12-16 实测规律，决策器采用**两级模型（规则剪枝 + 轻量微基准标定）**，并把结果写入 `plan.explain` 与设备缓存（同 KERNELCRAFT 的 `build/kernelcraft-calib/` 机制）：

1. **何时启用 `concurrent_modules = true`**：
   - 前提：同一 `MOLINKForce` 内存在 $\ge 2$ 个无数据依赖的并行分支（或扇出消费者），且各模块能力声明满足安全并发。
   - 判据：若串行总耗时 $T_{\text{serial}} = \sum_i t_i$ 中无单一模块占绝对主导且 GPU SM 利用率未饱和（由首轮短暖机 20 步实测 $T_{\text{concurrent}}$ vs $T_{\text{serial}}$，或查缓存），取实测更快者；若增益 $< 3\%$，默认关闭以减少 stream/event 维护复杂度。
2. **何时启用 `edge_sharing`（`none` / `edges` / `vectors`）**：
   - 设共享 `edge_builder` 开销为 $t_{\text{eb}}$，各消费者各自筛边开销之和为 $\sum_k t_{\text{sel},k}$，额外同步与反向归约开销为 $t_{\text{sync}}$：
     - 若模型各自步时 $t_k \gg t_{\text{sel},k}$（如 DPA4/MACE，单步数毫秒而筛边 < 0.1 ms）且已开并发：默认 `edge_sharing = none`（避免在多模型间引入生产者屏障）；
     - 若筛边/几何占比显著（如轻模型或大体系候选对 $> 10^5$）：在 `edges` 与 `vectors` 间按预估/短暖机择优。
3. **KERNELCRAFT 组 CV 标定补齐与 `cse: "auto"` 闭环**：
   - 为 `compiler/kernelcraft/` 的 8 类组 CV（RMSD、路径、配位数、回转半径、组心距离等）补充按 `(n_atoms, n_frames)` 参数化的 microbench，解决当前 cost model 绝对预测差两数量级的问题；
   - 让 `molink/forces/entries/kernelcraft_region.py` 在 `cse: "auto"` 时自动读取对应 GPU 架构的标定缓存（缺缓存时按配置决定是否现场快标或回退），不再静默退化为 `cse = true`；
   - 核对 `cv_torsion_table_bias` 与 `cv_table_bias` 的周期样条系数布局，一致后并入 `cv_group`。

---

### 3.3 不同 cutoff 模型的共享边表（P4.5）

当多个消费者在同一原子集合与周期性下有不同的截断半径 $r_1 \le r_2 \le \dots \le r_m$ 时：

- **生产者 `edge_builder`**：按 $r_{\max} = \max_k r_k$ 构建超集边表，同时可选输出每条边的距离标量 `edge_dist`（`float32[E]`）或在 `shared_vec` 模式下复用已有 `float32[4E]` 中的距离分量。
- **契约升级（`molink_module_buffer_contract`）**：
  - 生产者声明 `"rcut_nm": r_max` 与 `"superset_allowed": true`；
  - 消费者若支持掩码过滤，声明 `"rcut_nm": r_k` 与 `"accepts_superset_rcut": true`；
  - 插件与 HamiltonianIR 的比对规则从严格相等放宽为：**仅当消费者显式声明 `accepts_superset_rcut: true` 且生产者 `superset_allowed: true` 时，允许 `producer.rcut_nm >= consumer.rcut_nm`**；否则维持严格相等（保证 P3.10 负向安全不变）。
- **消费者侧**：JAX 导出侧对 `r >= r_k` 的超集边施加平滑截断掩码（能量和梯度在 $r \ge r_k$ 严格为 0，与各自筛边数值一致），反向汇总仍复用同一 `edge_builder` 通道。

---

### 3.4 ML 模块通用化（P4 剩余项）

1. **MACE 适配器入 SDK**：将实验目录中的 MACE JAX 适配器整理迁入 `molink/jaxmlp/models/mace.py`，统一暴露与 `dpa4.py`、`pair_mlp.py` 一致的导出接口（支持 `pair_radial="index"`、`shared_edges`、`shared_vec`、`--custom-call-lib cueq`）。
2. **通用厂商 Custom-Call 加载协议**：
   - 将当前 cuEquivariance 特有的 `cueq_plans.txt` / `LD_PRELOAD` / 环境变量提示抽象为通用的 `vendor_ops.json` 清单（放在模型导出目录内），包含：
     - `vendor`（如 `cuequivariance`）、`ops_version`、`cuda_version`、`sm_arch`；
     - `preload_libs`（支持本地盘覆盖路径映射，如 host-b `<home>/molink_rt/`）；
     - `required_env`（如 `{"CUEQUIVARIANCE_OPS_U1D_ALGOS": "4"}`——**不在代码里偷偷设置**，但启动前由 runtime 检查缺失并给出明确警告/报错，用户 2026-12-04："写脚本但是务必文档提示之后所有人"）。
   - 导出产物缓存键纳入 `(model_hash, sm_arch, pjrt_version, vendor_ops_version, form, capacity)`，防止跨卡（如 2080 Ti `sm_75` 与 5090 `sm_120`）误用错误 `.pjrt`。

---

### 3.5 `SidecarRunner` 接入通用事件调度（补齐 P0.3）

- 将 `molink/runtime/events.py` 的 `EventSchedule` 接入 `SidecarRunner`（与 `SegmentRunner` 共用同一份步号推进与同一步事件排序逻辑：`report` / `update` / `save`）；
- `SidecarRunner` 启动续跑时，同样把事件调度序列化进 `identity.json` 的运行身份节，调度变化时拒绝续跑，防止异步 sidecar 更新步号与历史轨迹错位。

---

## 4. 验收标准

| # | 内容 | 判据 |
|---|---|---|
| C1 | 静态契约核对（CPU） | 通过 `molink.compose` 拼装 cutoff 不一致（且未声明 `accepts_superset_rcut`）的双模型，在**创建 OpenMM Context 之前**由 HamiltonianIR 静态拦截并点名冲突字段 |
| C2 | 不同 cutoff 共享（P4.5，GPU） | `r=0.45 nm` 与 `r=0.60 nm` 两个模型共用 `r_max=0.60 nm` 的 `edge_builder`：能量与力对照各自独立筛边在浮点噪声内一致；越界负向测试（生产者 0.50、消费者 0.60）仍被拒绝 |
| C3 | 自动调度决策（2080 Ti & 5090） | 在 `pair_mlp` 大体系与 `DPA4/MACE` 双模型两种负载上，`concurrency: auto` + `edge_sharing: auto` 自动选中与人工最优配置一致的方案，且 `plan.explain` 给出清晰计时/判据 |
| C4 | KERNELCRAFT 组 CV 标定 | 标定后 cost model 对含 RMSD/路径/配位数的 `cv_group` 绝对时间预测误差从 2 个数量级收窄至 2 倍以内；`kernelcraft_region` 中 `cse: "auto"` 按标定切换 |
| C5 | MACE SDK & 厂商清单 | `molink/jaxmlp/models/mace.py` 走通导出与单测；缺少 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4` 时启动诊断给出明确提示而不静默写入环境 |
| C6 | `SidecarRunner` 事件调度 | 以 `report=60, update=100, save=250` 跑 600 步并在 175 步中断续跑，与连续运行逐段一致；修改调度后续跑被拒 |

---

## 5. 施工分步（建议）

1. **D1**：`SidecarRunner` 接入 `events.py`（补齐 P0.3，风险最低、立即可测）。
2. **D2**：MACE 适配器迁入 `molink/jaxmlp/models/mace.py` + `vendor_ops.json` 通用加载清单与产物架构校验。
3. **D3**：P4.5 不同 cutoff 共享（`edge_builder` 超集支持 + `buffer_contract` 放宽规则 + 消费者掩码 + 负向测试）。
4. **D4**：KERNELCRAFT 组 CV microbench 标定 + `kernelcraft_region` 接入 `cse: "auto"` + `cv_torsion_table_bias` 并入评估。
5. **D5**：`molink.compose` 顶层编排入口 + HamiltonianIR 静态契约核对 + 自动调度决策器（共享/并发）。

---

## 6. 待用户定

1. **P3.5 CUDA Graph**：此前 M-A 实测单 `MOLINKForce` 发射开销 < 2 µs；在多模块 DAG + 多 stream 场景下，是否等 D5 自动调度跑完有明确发射瓶颈证据后再开 P3.5，还是现在就纳入设计？建议先等实测依据（遵循 ARCH §13）。
2. **自动决策的暖机成本**：`auto` 首次在某张卡上遇到新组合时，是否允许跑 10–20 步短暖机并写进设备缓存（约 0.1–0.5 s），还是希望完全静态查表？
3. **`molink/ir.py` / `scheduler.py` 处理方式**：现有 10 月份的早期 IR/scheduler 单测（48 个）是否保留兼容，由新的 `molink.compose` 在其上增量对接，还是准备逐步替换？
