# MOLINK 施工计划 v0.1

> **Construction Plan — v0.1（2026-10-25）**
> 上游文档：`MOLINK_ARCHITECTURE_DESIGN_v0.1.md`（下称 ARCH）。本文是 ARCH §12/§17 的执行展开：
> 任务粒度到周、验收标准到命令、决策点到 ADR、失败路径到止损动作。冲突时以 ARCH 的物理正确性与 NON-GOALS 为准。
> 工时估算假设 **1 FTE**（一名全职开发者）；研究生实际按 0.5–0.7 FTE 折算，所有周数 ×1.5–2。
> 硬件假设：实验室 3090（sm_86）/ 4090（sm_89），PBS 集群 + NFS。**第一版范围：单机单 GPU、单进程**；多 GPU/多节点（MPI）一律 NON-GOAL（补进 ARCH §1.2 的建议）。

---

## 0. 施工总原则（五条，决定所有排序）

1. **证明链先行。** 项目的可发表产物是消融矩阵 A–E（ARCH §11.1），不是代码量。因此 benchmark harness 是第一个真正的交付物：W1 就把 A–E 五个槽位、统一输入体系和统一输出格式建好，之后每个 Phase 只是往槽位里填实现。先有尺子，再造东西。
2. **金标准锚点递进。** 每个 Phase 挂在一个可解析验证的计算上，数值 bug 当天暴露：
   - 锚点 1（Phase 1）：harmonic correction —— 能量/力有封闭解；
   - 锚点 2（Phase 2）：小型定形 descriptor MLP（无消息传递）—— 手写 forward + VJP 可与 Torch 逐张量对照;
   - 锚点 3（Phase 2 末 / Phase 5）：小型等变网络（MACE-tiny 级别）。
3. **编译器最后写。** Phase 0–2 不写自动 codegen，写的是 IR 数据结构 + 手工构造的 DAG + 声明式 legality 检查。真正的链接器/codegen 只在 G3（D 优于 C）通过后投入。这是"五亿 tokens 不进无效大重构"的施工化表述。
4. **fork 风险隔离。** 主线永远可用 stock OpenMM 跑（Tier 0 模式）。Phase 3 的改动全部住在 `adapters/openmm_enhanced/` 下的 patch series + 独立构建脚本，按"可上游"标准写，但不依赖上游接受。
5. **永远可演示。** 每个 Phase 结束有一条命令可跑的 demo：`demos/phaseN_demo.sh`。汇报、debug、自信三用。

---

## 1. 里程碑总览

| 周次 | Phase | 关键交付 | Gate / 判定 |
|---|---|---|---|
| W1–W2 | 0 调度边界侦察 | harness + BASELINE_AUDIT.md + A/B 基线数据 | **G0**：确认可消除的同步/拷贝 |
| W3–W8 | 1 SDK + DKMS 生命周期 | C ABI + manifest + Tool S native + OpenMM 插件 + CLI | **G1**：Tool S 无 Torch 在线运行且物理测试通过 |
| W9–W16 | 2 Scheduling IR + 局部链接 | IR + legality v0 + 调度器 v0 + 锚点 2 native | **G2**（W13）：native MLP forward+force 准确；**G3**（W16）：D 优于 C |
| W17–W24 | 3 OpenMM enhanced backend | patch series + event DAG + E 配置 | **G4**：E 优于 D ≥20%（选定混合负载） |
| W25–W30 | 4 Specialized linking | 缓存/bundle/presets/失效回滚 | **G5**：编译开销可摊销 |
| W31– | 5 泛化（条件启动） | 更多 MLP/CV/QM、非 OpenMM 前端 | — |

关键路径：harness → Tool S 通路（G1）→ D 消融（G3）→ E 消融（G4）。Phase 3 风险最高，W17 之前每周留 20% 时间做 Tier 1 的预研 spike（见 §6）。

---

## 2. Day 0：仓库与环境（W1 前半，2–3 天）

- **仓库骨架**：按 ARCH §13 建 目录（先空壳 + README 占位），`demos/`、`bench/` 追加为顶层目录。
- **版本锁定表** `env/locks.md`（第一个被 review 的文件）：

| 组件 | 要求 |
|---|---|
| OpenMM | 固定 minor（如 8.2.x），源码 checkout 同 tag 供阅读/patch |
| openmm-torch | 固定版本；**同时记录 TorchForce 与 PythonTorchForce 各自的行为**（ARCH 风险清单） |
| CUDA toolkit / 驱动 | 每张卡一份记录；3090 与 4090 分开 |
| PyTorch | 固定；记录 AOTInductor 可用性 |
| conda env | `conda env export` 快照入库，每台机器可重建 |

- **集群纪律**（对应 ARCH §9.4/§17）：
  - 编译临时目录、ccache、nsys 中间产物 → 节点本地 `/tmp` 或 scratch，不落 NFS；
  - 编译缓存成品 bundle → NFS（带 per-node lock 与只读共享）；
  - profile / benchmark 作业走 PBS 交互式（`qsub -I`）或指定队列脚本，**CI 不自动投 PBS**；
  - benchmark 一律固定 GPU、独占模式，报告里写明卡型号与驱动。
- **测试与 demo 约定**：`pytest tests/` 全绿是每个 Phase 出口条件之一；`demos/phaseN_demo.sh` 一条命令跑通且输出 human-readable 摘要。

---

## 3. Phase 0 — 调度边界侦察（W1–W2）

### 任务

| ID | 任务 | 交付物 | 验收 |
|---|---|---|---|
| P0.1 | 体系生成脚本（固定种子） | `bench/workloads/`：1k 水盒 / 10k–30k 蛋白+水 / 100k 大体系，各出 system.xml + state | 三个规模任意机器重建逐位一致 |
| P0.2 | benchmark harness 骨架 | `bench/run.py --system S --variant {M,A,B} --steps N --out runs/<stamp>/` | 同配置重复跑，step 时间 P50 波动 <5% |
| P0.3 | 插桩 adapter | NVTX 区段（step / force / neighbor / copy）+ CUDA events 计数（host sync、H2D/D2H/D2D） | 零插桩 vs 插桩的 step 开销 <3% |
| P0.4 | nsys 采集与解析 | `bench/analyze.py`：nsys sqlite → 统一 timeline JSON（每步 sync 数、拷贝字节、kernel top-N） | 每个（体系 × 变体 × GPU）有 JSON |
| P0.5 | 基线测量 | 变体 M（纯 MM）/ A（openmm-torch 固定版本）/ B（Torch 自身 CUDA Graphs）全矩阵 | 数据入库 + markdown 自动报表 |
| P0.6 | 审计报告 | `docs/BASELINE_AUDIT.md`：瓶颈排行榜 + 每 bottleneck 归因（调度边界 / 物理必需 / 框架税） | **G0 判定写明结论** |

### 变体与体系的矩阵

- 变体：M、A、B（E 槽位的 harness 接口 W1 就留好，Phase 3 才有实现；C/D 同理，Phase 1/2 填）。
- 体系 × 5 类负载（ARCH §11.2）：纯 MM、MM+CV/Bias、MM+小 MLP、MM+大 MLP、MM+黑盒（W2 先做前三）。
- GPU：3090、4090 各跑一遍，不混用结论。

### G0 判定标准（写死，防事后合理化）

至少在 2 个（体系 × MLP）组合中，profile 证据显示 ≥15% 的 step 时间消耗在**可归因于模块边界**的同步/拷贝/launch 上（对照 M 基线）。不达标 → 转 ARCH §11.5 G0 的"换负载或放弃此瓶颈"，不进入 Phase 1 编译器投入（Phase 1 的 ABI/通路部分仍可做，因为它同时服务工程目标）。

---

## 4. Phase 1 — SDK + DKMS 模块生命周期（W3–W8）

### 周排程

| 周 | 内容 |
|---|---|
| W3 | `sdk/include/molink/abi.h` v0.1 + manifest JSON Schema + 校验器（纯函数，单测覆盖） |
| W4 | buffer registry（三条 ownership 规则）+ Tool S（harmonic）native CUDA kernel + 解析参考实现 |
| W5 | `MOLINKForce` OpenMM 插件：Reference 平台先通，CMake 仿 openmm-torch 模板 |
| W6 | CUDA 平台 kernel：坐标/力 device-resident 直传，无 host 往返 |
| W7 | `molink module inspect/install/build --validate` CLI + 本地缓存雏形（键先简化为 module+ABI+sm） |
| W8 | 物理 gate 全跑 + 消融 A vs C（harmonic 场景）+ **G1 评审** |

### ABI v0.1 草案（提案，实现在 ADR-001 定稿）

```c
/* 生命周期 */
molink_status molink_module_create(const molink_manifest_desc*, molink_module_handle**);
molink_status molink_module_destroy(molink_module_handle*);
const molink_manifest* molink_module_describe(molink_module_handle*);
/* 资源 */
molink_status molink_module_bind_buffers(molink_module_handle*, const molink_buffer_map*);
molink_status molink_module_select_variant(molink_module_handle*, const char* variant_id);
/* 执行（Phase 1: 单 stream 同步；Phase 2: stages + events） */
molink_status molink_module_enqueue(molink_module_handle*, molink_stream, const molink_event_set* wait, molink_event* signal);
/* 验证与诊断 */
molink_status molink_module_validate(molink_module_handle*, const molink_reference*, molink_report**);
const char*    molink_module_last_error(void);
```

边界纪律：C ABI 边界、C++ SDK 封装（ARCH ADR-001 建议）；ABI 中**不出现** OpenMM、Torch 类型；`molink_report` 是 Phase 0 timeline JSON 的生产者，harness 直接消费。

### Buffer ownership 三规则（实现于 buffer registry）

1. **OpenMM-owned**（positions/box/主 force buffer）：模块只读映射；指针仅在 enqueue 回调内有效，由 runtime 传入，模块不得缓存。
2. **Runtime-owned**（neighbors 等共享资源）：runtime 分配与失效，按 manifest `invalidates_on` 触发重建。
3. **Module-owned**（forces_s/energy_s）：模块分配、导出指针，runtime 在依赖满足后合并。

### 物理 gate（初始容差提案，FP64 路径）

| 项 | 容差 |
|---|---|
| 单帧 ΔE vs 解析解 | < 1e-8 相对 |
| 每原子 ‖ΔF‖ max/RMS | < 1e-8 相对（FP64）；mixed 精度另立表，W8 评审定 |
| NVE 1000 步能量漂移 | 与等价 OpenMM 原生 CustomForce 同量级（差 <2×） |

### G1 出口条件

Tool S 全程无 Python/LibTorch 在线运行（`ldd` 产物 + 进程无 libtorch 佐证）；物理 gate 通过；A vs C 报告显示 C 消除了 A 中的哪些 sync/拷贝（直接引用 Phase 0 的瓶颈排行榜，闭环）。

---

## 5. Phase 2 — Scheduling IR + Module-local linker（W9–W16）

| 周 | 内容 |
|---|---|
| W9–W10 | Task/Edge/Buffer IR 结构 + JSON 序列化 + schema；手工 DAG 构造 API（C++，Python 绑定可选） |
| W11 | legality v0：**只查声明，不推导**——读写集冲突、alias 违规、缺 PBC/精度/原子序声明 → 直接降 opaque |
| W12–W13 | 锚点 2（descriptor MLP，定形）手写 CUDA forward + VJP，逐张量与 Torch 对照；**G2 判定** |
| W14 | 调度器 v0：拓扑排序 + variant 查表选择（离线 profile.json）+ 双 stream（compute/transfer）+ event 图执行器 |
| W15 | 消融矩阵补全：C（native 黑盒）vs D（native + 导出 DAG 重排）× 全体系 × 双卡 |
| W16 | `docs/` B/C/D 报告 + **G3 评审** |

### 设计纪律

- IR 第一版是**数据结构 + 序列化 + 检查器**，不是编译框架。MLIR 迁移决策推迟到 W16 评审（ADR-002）：届时手里有 B/C/D 数据，按"legality/调度代码的真实复杂度"决定，而不是按对 MLIR 的想象。
- 调度器 v0 的自由度刻意限制：不做 fusion、不做跨模块合并、不做自动 codegen。D 与 C 的差别**只**来自：重排（拓扑内合法浮动）、variant 按实测选择、双 stream 重叠传输。这让 G3 的归因干净。
- AOTInductor 试点（W13 并行小任务）：同一锚点 2 模型 AOT 导出，对照手写版的数值与性能——为 G2 失败时的 fallback 和 Phase 4 的编译路径积累数据，不阻塞主线。

### G3 判定标准

选定 ≥2 个混合负载，D 相对 C 的 step 关键路径减少 **≥10%**（比 G4 的 20% 保守，因为 v0 调度自由度小）。不达标 → 调度层收缩为"variant 选择 + 传输重叠"两件事，Phase 3 降级为可选调研，项目重心移向"去框架化 + 模块化工程贡献"（仍是可发表/可用的结果，叙事相应改写）。

---

## 6. Phase 3 — OpenMM enhanced backend（W17–W24，风险最高）

**前置 spike（W9 起，每周 ≤20% 时间）**：读 OpenMM CUDA 平台源码（`CudaPlatform`/`CudaContext`/`ForceImpl` 执行序），产出 `docs/OPENMM_HOOK_MAP.md`——哪里能插 event、哪里 force 合并、哪里有隐式同步。W16 评审时据此决定 Phase 3 的精确切口，避免 W17 才第一次读源码。

主线：

| 周 | 内容 |
|---|---|
| W17–W18 | 实验分支：`SchedulableForce` / `ExecutionGraphProvider` 接口草案 + force staging buffer；未转换 ForceImpl 一律 opaque node |
| W19–W20 | event DAG runtime：模块任务与 OpenMM 内置 kernel 在 force 边界合并；CPU pool 只承担已验证有益的 descriptor 类任务 |
| W21–W22 | 稳定性：CUDA Graph 捕获失败/邻居重建/动态形状的 fallback 路径全覆盖 |
| W23 | E 消融全矩阵（M/A/B/C/D/E 同 harness 同体系） |
| W24 | **G4 评审**：E vs D ≥20%（ARCH §11.5 目标） |

工程纪律：patch 以 quilt-style series 管理，每 patch 独立可回滚；CI 矩阵 = {stock OpenMM, patched} × {3090, 4090} × smoke 体系；patch 分支每周 rebase 一次上游 tag，冲突超一天即触发"收缩 patch 面"讨论。

---

## 7. Phase 4 — Specialized linking + Profiles（W25–W30）

- W25–W26：缓存键全套（ARCH §9.3）+ bundle 布局 + 增量 relink；
- W27–W28：`compat/native/hybrid/specialized` presets + `molink benchmark --compare` 出对比报表；
- W29：失效与回滚演练：换驱动版本、换 CUDA、换模型权重 → 自动检测失效并回退 native/compat；
- W30：**G5 评审**：长轨迹（≥10⁶ 步量级）上 specialize 的编译+profile 开销摊销为正（ARCH §6.4 公式实测）。

---

## 8. Phase 5 — 泛化（W31+，条件启动）

前置：G4 通过。内容按 ARCH §12 Phase 5：锚点 3（等变小网）、CV/Bias、MTS、黑盒 QM/MM adapter、第二个引擎前端。**G4 未过则本 Phase 不启动**，收尾动作改为：把 Phase 1–2 的 ABI + 去框架化成果整理为工具论文/软件文章。

---

## 9. ADR 决策时间表（把 ARCH §16 排进日历）

| ADR | 议题 | 决策时点 | 当前倾向 |
|---|---|---|---|
| 001 | C ABI vs C++ 接口 | **W3 前** | C ABI 边界 + C++ SDK 封装 |
| 002 | IR 是否基于 MLIR | W16（G3 评审） | 先自建轻量结构，数据在手再定 |
| 005 | 力计算微分方案 | W13（G2 时） | 手写 VJP（锚点模型）+ AOT fallback |
| 003 | CudaContext 暴露方式 | W18（依 OPENMM_HOOK_MAP） | 最小 patch：buffer view + event hook |
| 004 | 邻居表共享协议 | W20 | 先共享触发信号，不共享数据结构 |
| 006/007/008 | 动态行为/无 host 复制/内置 kernel 暴露 | Phase 3 内逐个 | — |
| 009/010 | bundle 兼容/退回策略 | W26 / W29 | — |

---

## 10. 测试与 CI 策略

| 层 | 内容 | 运行处 |
|---|---|---|
| unit | manifest 校验、buffer registry、IR 序列化、legality 判定 | 开发机 CPU，每次 commit |
| physics | 能量/力容差表、PBC/reorder/accumulation 一致性、NVE/NVT 分层协议 | 开发机 GPU，每次 commit |
| integration | 短 MD（10³–10⁴ 步）+ timeline 断言（如"sync 次数不高于基线"） | 专用 GPU 机 nightly |
| benchmark | 消融矩阵全量 + 报表生成 | **手动/weekly 触发，不进 PBS 自动队列** |

红线：性能优化 PR 必须先有对应 physics 测试再合入；timeline 断言失败视同功能失败。

---

## 11. 风险与止损（施工视角，衔接 ARCH §11.5）

| 触发信号 | 止损动作 |
|---|---|
| G0 不过（边界开销 <15%） | 收缩到"可归因瓶颈"负载；全都不足 → 项目转向去框架化工程线 |
| G1 卡在 OpenMM 插件数据通路 | 降级为 C++ CustomForceImpl 内联路径先通，插件化后移，**不弃物理 gate** |
| G2 手写 VJP 精度/工期超支 | 该模型转 AOT 导出路径，G2 结论如实写"非全手写"，G3 照常 |
| G3 不过 | 调度层收缩（§5）；Phase 3 降为调研 |
| G4 不过 | 不做全局编译器；收尾为工具论文（§8） |
| Phase 3 patch 维护成本失控（rebase 冲突 >1 天/周） | 缩 patch 面到 buffer view + event hook，E 消融按缩减版口径出 |
| 单人 bus factor / 工期 ×2 | Phase 2 起强制每周 demo + 文档，保证任意时点项目可交接 |

---

## 12. 第一周逐日清单

- D1：仓库骨架 + `env/locks.md` 版本锁定 + conda 快照；3090/4090 各验证一遍安装。
- D2：`bench/workloads/` 三个体系生成（固定种子，重建一致性检查）。
- D3：`bench/run.py` 骨架 + 变体 M 跑通 1k 体系，timeline JSON 出第一份。
- D4：变体 A（openmm-torch 固定版本）+ NVTX/events 插桩；对照无插桩开销。
- D5：变体 B（CUDA Graphs）+ 首次 nsys 全量采集（PBS 交互式）。
- D6–D7：`bench/analyze.py` 出第一张瓶颈排行榜；BASELINE_AUDIT.md 开写，G0 证据链成型。

**W2 末出口**：BASELINE_AUDIT.md 定稿、G0 有明确判定、harness 的 A–E 五槽位接口冻结（后续 Phase 只填实现，不改尺子）。
