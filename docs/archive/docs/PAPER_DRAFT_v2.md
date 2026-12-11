# 论文草稿 v2(2026-11-17;v1 初版 2026-11-15,取代 `PAPER_DRAFT_v0.md`,v0 保留作记录)

> **v1 → v2 变化(2026-11-17)**:
> 1. **叙事两层 → 三层**(用户 2026-11-16 定的三层分工,代码已按此重组):HamiltonianIR(物理准入 / 插件库,`physics/hamiltonianir/`,244 passed)+ MOLINK(接入·调度·资源底座,`molink/`)+ KERNELCRAFT(step 内 GPU 组合编译,`compiler/kernelcraft/`)。Abstract、§1、§2 重写,**§1/§2 升为全文代稿**(提纲注记 → 英文正文,证据标签保留);Fig.1/Fig.2 说明更新。
> 2. **JAXPBSA 从 TODO[R1]("integration not started")换血为实测**:observer 通路转正 `molink/observer/`(58 测试,molink 全套 125 passed);S4(23,847 原子)与同步路径 20 列逐位相同;A3(RTX 5090,20 万步 × 3,无 MPS)MD 开销与模块自带 async reporter 分不出差别(5000 间隔 9.95% vs 9.86%,25000 间隔 1.77% vs 1.44%,帧延迟 ~0.085 s);resident 池二建 13.7 s → 0.00 s。§2.1/2.3、§5.6、§6、台账、Fig.2 更新。
> 3. **§6 新增跨框架融合边界段**(JAX fuse 与 OpenMM fuse 为何不直接合、何时只调度不融合)——回答用户 2026-11-16 之问,与 "compiler rather than scheduler" 定位同源。
> 4. **诚实纪律不变**:JAXPBSA 走通的是 MOLINK 底座,**未过 HamiltonianIR 准入**(平移阈值 / 插件形状 / 注册表三缺口,§2.0)——准入闭环立为新空格 `TODO[H1]`;三层正式接口(准入 ↔ 底座调度权)未定,表述以 ADR 草稿 `docs/ADR_2026-11-16_THREE_LAYER_SPLIT.md` 所载用户原话为限,不超出。
> 仍然开着的空格:旗舰表末行(TODO[2b],OpenMM 宿主内 KC 融合,依旧全文最关键)、TODO[H1](准入闭环)、A3-MPS(资源占用对照,脚本已备未跑)、JAX/XLA 对照臂(待用户定)、DRAM bytes(权限受阻)。
> 规矩不变:每个数字带证据路径;推断一律标"(解释,未逐项核实)"。
>
> **v0 → v1 变化(2026-11-15,存档)**:V1-4…V1-7 全部数据填入(archive/handoffs/HANDOFF_2026-11-15,已封存;四批 RESULTS)。Abstract、§3、§5 重写;新增负例、摊销、边界、诚实缺口四小节。openmm-ES 增强采样链收官(`ost_geom_bias` 0.8.5/0.8.6:16+ CV 族、static/MetaD/OPES/eABF 全链),其数字为**对方项目实测**,一律标"对方报告"。
> **防撞车**:openmm-ES 有自己的 manuscript(CV/bias 模块库与应用层)。本文引用它;本文的主张只落在 admission + substrate 合同 + 组合编译 + 验证方法学,应用层数字引用并标注来源。

---

## Title(候选)

1. Contract-Based Module Integration and Physics-Constrained Execution Compilation for Composable Molecular Simulation
2. Modules Stay Independent, the Compiler Pays for Composition: a Substrate and Step Compiler for Molecular Simulation
3. Fusion, Not Graphs: Physics-Constrained Compilation of Composable Molecular Simulation Steps
4. Admission, Integration, Composition: a Three-Layer Infrastructure for Composable Molecular Simulation

## Abstract(v2,数字全部实测)

New simulation methods are typically developed as independent modules, yet composing several of them into a single simulation multiplies kernel launches, synchronizations, and intermediate global-memory traffic, and burdens each author with integration glue. We present a molecular-simulation infrastructure organized as three cooperating layers: (i) a physics-admission layer that checks whether a declared composition — which Hamiltonian terms a plugin replaces or adds, and what physics it claims — is self-consistent before anything runs; (ii) a declarative module contract and substrate — spanning module kind (force / observer), timing (same-step / lagged), process placement (in-process / sidecar), and framework (C ABI / JAX worker) — that admits externally developed methods into a production host without per-combination glue; and (iii) a physics-constrained step compiler that partitions the composed step by domain legality rules, fuses what is legal, and verifies every accepted transformation against unfused execution. On umbrella-sampling workloads hosted in OpenMM, a contract-integrated bias module adds 13 µs/step versus 464 µs/step for a TorchScript path (≈35×, RTX 2080 Ti; ≈72× on RTX 5090); in production-like well-tempered metadynamics runs on the same substrate (DHFR, RTX 5090), the contract path sustains 1098 vs 579 ns/day against a thread-tuned openmm-plumed configuration on a 2D φ/ψ CV (1.90× loop throughput) and 1041 vs 410 ns/day on a ~10⁵-pair coordination CV (2.54×). A JAX-based online free-energy analysis (per-frame MM-PBSA) integrates through the lagged-observer contract with zero changes to the module and per-frame bitwise identity to its own synchronous path; across 200,000-step runs (RTX 5090), its MD overhead is indistinguishable from the module's own asynchronous reporter (9.95% vs 9.86% at a 5,000-step interval, 1.77% vs 1.44% at 25,000). On steps carrying 32 GPU-local collective variables, compilation reduces kernels per step from 91 to 12 and step time by 2.10× (RTX 2080 Ti) / 2.78× (RTX 5090). CUDA-graph replay alone yields at most 1.05×: with one synchronization per step, the marginal cost of composition is kernel execution and intermediate traffic, not launch scheduling — the gain comes from fusion. A calibrated cost model rejects a fusion that would serialize parallel work (measured 18–56× slower) and keeps the kernel boundary; across 12 workloads its plans are within 0.3% of the measured fastest. Every accepted transformation passes a numerical-identity gate (worst 2.7e-15 across energy records, per-operator components, and final states); one-shot compilation amortizes after ≈810 (2080 Ti) / 445 (RTX 5090) steps, with the first step already at steady-state latency. We characterize where composition compilation pays — many small operators, launch-bound regimes — and where it does not (1.1× at N=4096 as a single physical kernel dominates), and report negative and unexplained results as first-class outcomes.

---

## 1 Introduction

**(v2:本节为全文代稿;证据标签 [M: 实测 / D: 设计稿] 投稿时删除,推断句已标注)**

New simulation methods — bias potentials, collective-variable analyses, machine-learned force terms, online free-energy estimates — are typically developed as independent modules, outside the engine they must run in. Integrating one into a production GPU molecular-dynamics engine requires far more than an energy or force implementation: the author must manage device execution and memory placement, coordinate conventions and periodic boundaries, force-accumulation order, parameter- and table-update timing, error propagation, and restart semantics. Every method repeats this work, and when the added calculation is cheap, the coupling — not the method itself — dominates the cost of the composed step: T_step = T_MD + T_algorithm + T_coupling, with T_coupling paid on every step for the lifetime of the simulation [D: PROJECT_POSITIONING §3]。Composition compounds the problem: combining several modules multiplies kernel launches, synchronizations, and intermediate global-memory traffic, and burdens each author with integration glue specific to that combination.

Existing answers each address one slice of this. Engine extension points — CustomCPPForce-style C++ forces, TorchScript force plugins, patched analysis loops such as openmm-plumed — provide a place to compute, but each carries its own integration cost and per-combination glue [D: §6 定位,对照 CustomCPPForceImpl / openmm-torch / openmm-plumed]。CUDA-graph replay is the prevailing engineering answer to "many small kernels"; our measurements say it addresses launch overhead only: under the one-synchronization-per-step discipline of a standard MD step, replay alone recovers at most 5% on every workload and both GPUs we test [M: v1_7 ablation]。The recoverable cost of composition lies elsewhere.

This paper presents an infrastructure for composable molecular simulation organized as three cooperating layers, each answering a different question. A **physics-admission layer** (HamiltonianIR) answers *whether declared physics can compose*: it checks that a plugin's declaration — which Hamiltonian terms it replaces or adds, in what units, with what claims — is self-consistent, that compositions do not double-count or silently drop terms, and, as design not yet exercised end-to-end, that an implementation matches its declaration; it admits, re-verifies on identity change, and retires plugins as a managed library [D: PROJECT_DESIGN §3–§8;代码已并入 `physics/hamiltonianir/`]。A **declarative module contract and substrate** (MOLINK) answers *who runs, when, in which process, with which resources*: modules declare their kind (force / observer), timing (same-step / lagged), process placement (in-process / sidecar), and framework (C ABI / JAX worker), and the substrate provides device access, coordinate and force buffers, periodic-boundary handling, parameter- and table-update mechanics, and error propagation once, for all modules [D: CONTRACT v0.2;代码 `molink/`]。A **physics-constrained step compiler** (KERNELCRAFT) answers *how the composed step's operators share the GPU*: it partitions the step by domain legality rules, fuses what is legal, lowers to kernels, plans memory, and — decisively — can answer *no*: a calibrated cost model rejects fusions that would serialize parallel work, and every accepted transformation is verified against unfused execution [D: KERNELCRAFT RFC;M: V1 各批 RESULTS]。

Measured on production-like workloads, the contract path makes integration cheap and its cost predictable. A contract-integrated bias module adds 13 µs/step where a TorchScript path adds 464 µs/step (≈35× on RTX 2080 Ti, ≈72× on RTX 5090) [M: 2026-11-03_perf_overview、2026-11-04_fulda_5090];in well-tempered metadynamics on DHFR (RTX 5090) the contract path sustains 1098 ns/day against 579 for a thread-tuned openmm-plumed configuration on a 2D φ/ψ CV (1.90× loop throughput) and 1041 against 410 on a ~10⁵-pair coordination CV (2.54×) [M,对方报告: 2026-11-05_metad_profile、2026-11-07_metad_coordination]。A JAX-based online MM-PBSA analysis integrates through the lagged-observer contract with zero changes to the module and per-frame bitwise identity to its own synchronous path; across 200,000-step runs (RTX 5090) its MD overhead is indistinguishable from the module's own asynchronous reporter (9.95% vs 9.86% at a 5,000-step interval, 1.77% vs 1.44% at 25,000) [M: 验收 §9]。On synthetic steps carrying 32 GPU-local collective variables, compilation reduces kernels per step from 91 to 12 and step time by 2.10× (RTX 2080 Ti) / 2.78× (RTX 5090); every accepted transformation passes a numerical-identity gate (worst 2.7e-15 across energy records, per-operator components, and final states); one-shot compilation amortizes after ≈810 / 445 steps with the first step already at steady-state latency [M: v1_7、v1_3]。

Two findings organize the evaluation. First, *fusion, not graphs*. Graph replay alone (B2 vs B1) yields 1.00–1.05× everywhere and adds at most 2% on top of fusion (B4 vs B3); fusion alone (B3 vs B1) is the entire effect — 2.07× / 2.75× at 32 CVs, decaying to 1.11× / 1.21× at N=4096 where a single physical kernel dominates. The natural reading — with one synchronization per step, the marginal cost of composed modules is kernel execution and intermediate global-memory traffic, not CPU launch scheduling — matters because the prevailing remedy for many small kernels is graph replay [M: v1_7 ablation;解释未用 nsys 逐项核实,论文作 interpretation,不作 measured claim]。Second, *the compiler must be able to refuse*. A single-block fusion of a large contact CV serializes parallelizable work and measures 18–56× slower than unfused; the cost model rejects it on both architectures and keeps the kernel boundary — and for a workload carrying one large CV only, refuses to fuse at all (its single-block plan predicted 8 ms against 245 µs unfused) [M: v1_6、v1_7]。Across 12 workload×machine groups, the cost model's plans are within 0.3% of the measured fastest [M: v1_6]。

**Contributions.**
1. A three-layer infrastructure — physical admission of declared compositions, a declarative module contract spanning kind / timing / placement / framework axes, and a physics-constrained step compiler — with each layer's scope deliberately separate (§2, §3).
2. A verified step compiler: legality rules with cited rejections, template lowering, a CUDA-graph executor with per-phase capture, a memory planner whose refusals are legality decisions of the same character as fusion rejections, and a calibrated cost model that can reject; every accepted transformation passes a numerical-identity gate against unfused execution (§3, §4).
3. A verification methodology: identity gates per transformation, a static verifier against an injected-defect matrix, CPU-oracle and cross-engine parity, and versioned tolerance policies with calibration history (§4).
4. An evaluation that separates integration, fusion, graph replay, and memory planning on two architectures with interleaved, order-rotated repetitions; reports one-time compile costs and amortization; measures the contract path against a thread-tuned incumbent in production-like enhanced sampling; and reports what could not be measured — including a 2–6% planner regression on one GPU that remains unexplained — as first-class outcomes (§5, §5.7).

One honesty note is kept visible from the introduction onward: the admission layer's loop has not yet admitted a real external plugin end-to-end — the first case (JAXPBSA) passes the substrate, not admission — and §7 states this as a limitation, not a result.

## 2 The three-layer substrate: admission, contract, execution

**(v2:本节为全文代稿;证据标签投稿时删除,推断句已标注)**

The three layers answer different questions and own different IRs. HamiltonianIR decides whether declared physics can compose — its IR is the Hamiltonian itself: terms, units, λ. MOLINK decides who runs, when, in which process, with which resources — its IR is the scheduling graph (Task / Edge / Buffer) with read-write legality. KERNELCRAFT decides how the step's operators share the GPU within one step — its IR is the step IR (L1–L4). The three IRs have similar names and disjoint jobs; none duplicates another. Conventions are pinned once: physical constants follow measured OpenMM values (the energy of two unit charges 1 nm apart measures 138.93545764438198 kJ/mol on both OpenMM 8.5.2 and 8.6.1 Reference platforms) [M: ADR §3], and naming, directory layout, manifest format, and error-code prefixes follow MOLINK [D: ADR,按用户 2026-11-16 原话整理;方向已获用户 2026-11-17 确认,接口细节待定]。

### 2.0 Physical admission (HamiltonianIR)

The admission layer answers a question the other two do not: *physically, can this compose?* Its object is the Hamiltonian-level declaration, not the schedule. A plugin states which Hamiltonian terms it replaces or adds, in what units, with what claims; the layer checks that the declaration is self-consistent, that a composition does not double-count or silently drop terms, and that what runs matches what was declared. Admission proceeds in three stages — declaration, static audit, black-box execution checks. A check-once policy keyed on five identity classes (physical definition; algorithm implementation — code, weights, dependencies; compilation conditions; validation scope; dynamic inputs, which are only evaluated, never re-admitted) decides when a previously admitted plugin must be re-checked. The lifecycle runs admit → compose → execute → change-detection → re-verify → replace-or-retire, with declarations, implementation identities, and evidence retained after retirement so past combinations can be replayed [D: physics/hamiltonianir/docs/PROJECT_DESIGN.md §3–§8]。The layer is merged into this repository as `physics/hamiltonianir/`; its suite passes 244 checks in the new location [M: projects/README.md]。

**写作纪律(不得超出)**:准入闭环尚未被任何真实外部插件完整走过。第一例定为 JAXPBSA(用户 2026-11-16 原话:"先过 HamiltonianIR 准入 👉 属于完全 新的算法 比如 jaxpbsa 然后不用了我就可以拆了");它目前走通的是 MOLINK 底座接入(§2.3、§5.6),**未过准入**,已知三缺口:(a) 黑盒检查的平移不变阈值(相对 1e-10)对网格固定型 observable 大概率不适用——JAXPBSA 的网格固定在空间里、"网格不动、只动坐标",平移后离散化改变,判据待另定;(b) 插件形状只有单一能量(或能量+力),装不下 JAXPBSA 每帧 20 列输出;(c) 注册表/停用动作未实现,"拆"目前只是求值时不传入(以上读代码推出,未运行)[D: ADR 草稿 未确认 §5]。MLP 类 force 插件的准入缺口同理:黑盒阈值按 float64 演示插件标定(fp32 MLP 过不了平移 1e-10、FD 噪声大)、GPU atomic 累加不保证逐位确定、`energy_channel` 单槽表达不了"一次替换键项 + LJ + 区域静电"、能量零点与 ML/MM 耦合方式无处声明 [D: ADR 未确认 §6]。`TODO[H1]` = 补齐三缺口,让第一例走通"准入 👉 接入 👉 拆掉"。

### 2.1 The module contract and substrate (MOLINK)

The contract is declarative. A module ships a manifest stating what it computes and what it requires, along four axes: module kind (force / observer), timing (same-step / lagged), process placement (in-process / sidecar), and framework (C ABI / JAX worker). Three classes of information stay separate: the manifest fixes capabilities at module-release time; instance configuration (atoms, CV lists, parameter names, table layout) is fixed when an instance is created; per-binding state (buffer pointers, box vectors, parameter values) is supplied at each evaluation [D: CONTRACT_v0.2 §3;POSITIONING §4.2]。The substrate implements the shared mechanics once for all modules — device access and standard buffers, internal atom ordering and periodic restore, force accumulation, parameter and table commit, error propagation — so that the module author writes only the method's own computation.

Implemented status, stated precisely (per the code-verified index): the Python validator accepts the v0.1 `force_provider` combination (`molink/manifest.py`); the v0.2 observer combination (lagged, sidecar process) is implemented in `molink/observer/` — 58 tests, molink suite 125 passed, `import molink` loads neither observer nor jax [M: INDEX §1;HANDOFF_2026-11-16 补记]; the remaining axis combinations are declared in the contract but not yet implemented, and are cited as such wherever they appear. The lagged-observer axis now has its first production-tenant measurement — JAXPBSA (§2.3) — so its row in the project × axis matrix (Fig.2) is measured, not in-progress. Three items around it stay open and are reported as such: official connector consolidation (~420 lines of resident-worker / backpressure / lag-alignment glue to be absorbed into the runtime in exchange for a ~30-line entry plus a manifest) has no settled file home [D: JAXPBSA_CONNECTOR_ZCODE.md §1;HANDOFF §3.4]; the HamiltonianIR admission loop for this first case is `TODO[H1]` (§2.0); the MPS-shares comparison is prepared but not run (§5.7). JAXPBSA itself is main-frozen and finishing its own paper, so the citation direction is clean.

### 2.2 The force path grown over the contract (openmm-ES)

The in-process force path is no longer a single-module smoke test. On top of the contract, the collaborating project built a full CV/bias module library, `ost_geom_bias` (0.8.5; group-chaining fix 0.8.6 verified): 16+ CV families — distance / angle / torsion / position, group COM/CENTER, COMBINE, coordination/contacts, ALPHARMSD/ANTIBETARMSD, RMSD OPTIMAL/SIMPLE, gyrate, hydration, PATHMSD s/z, q4/q6, local_q4/local_q6 — with static / MetaD / OPES tables and 1D/2D eABF sharing one runtime; 148–150 module tests pass on RTX 5090 [M,对方报告: openmm-ES docs/STATUS.md;experiments/2026-11-15_regression]。Parity checking was upgraded from self-comparison to direct comparison against the plumed driver: RMSD/PATHMSD energies 9.1e-11 and forces ≤ 6.6e-6, after aligning both sides to the float32 coordinates the modules actually see [M: 2026-11-14_molink_plumed_rmsd]; after the group PBC-chaining fix, three legs (direct / TorchForce / MOLINK) agree with openmm-plumed, including a new test with chains crossing more than half the box width [M: 2026-11-14_molink_group_timing]。

### 2.3 Measured cost of integration

Integration cost moved from µs-level smoke tests to production-form enhanced sampling (DHFR, 23,558 atoms, CUDA mixed, RTX 5090; the collaborating project's own measurements, cited as such):
  - **WT-MetaD 端到端**:2D φ/ψ — MOLINK 1098 vs openmm-plumed(8 线程)579 ns/day,环内吞吐 1.90×(MOLINK 侧含 sidecar、段提交、后台 checkpoint);whole `Job.run()` 中位 840 ns/day。1D coordination(~10⁵ 对)— 1041 vs PLUMED(16 线程)410 ns/day,2.54×(脚注:PLUMED 拉长了 switch,定义略异,如实注明)[M:2026-11-05_metad_profile;2026-11-07_metad_coordination]。
  - **逐 CV 每步开销**:OPTIMAL RMSD(159 CA / 1268 重原子)native +0.040/+0.077 vs PLUMED +0.149–0.177 ms/step;PATHMSD 比 PLUMED 最快线程设置低 2.6–3.8×;多 group angle/torsion/COMBINE — MOLINK +0.004–0.031 vs TorchForce +0.26、PLUMED-16 +0.14–0.19 ms/step [M:2026-11-08_molink_rmsd;2026-11-11_molink_pathmsd;2026-11-14_molink_group_timing]。
  - **邻居表服务闭环**(真实消费者):hydration(W=7023, L=256)全部对 +0.1419 → 邻居表 +0.0581 ms/step(2.44×),整步 1.42× [M:2026-11-11_molink_neighbor_hydration]。
  - **observer 通路端到端(lagged + sidecar 进程,v2 新)**:JAXPBSA 在线 MM-PBSA,S4(23,847 原子、溶质 1,835),RTX 5090,20 万步 × 3,无 MPS——MOLINK 通路与模块自带 `AsyncPBSAReporter` 的 MD 吞吐**分不出差别**:间隔 5000 步开销 9.95% vs 9.86%,25000 步 1.77% vs 1.44%;帧延迟两边 ~0.085 s。逐帧输出与同步路径 20 列逐位相同(含 flag 分支);resident worker 池使第二个 reporter 构建 13.7 s → 0.00 s,构建缓存修复 29–41 s → 11.5 s(async 6.6–8.8 s)[M: docs/archive/docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md §1–§9;experiments/2026-11-15_jaxpbsa_observer_poc/RESULTS.md §6–§7;out/a3_fulda.jsonl、a3_fulda_b8.jsonl、resident_*.json]。诚实脚注:MOLINK 通路在 MPS 下的数字未测(推断与 async 同降,未证实);A3-MPS 已备未跑。
  - 早期 umbrella 冒烟(35×/72× vs TorchForce)保留为 TorchScript 对照的最早一档 [M: 2026-11-03_perf_overview、2026-11-04_fulda_5090]。
  - **诚实脚注**(对方如实记录,本文照登):Steinhardt 内部 Q 相对 PLUMED 仅 ~1e-12(TorchForce 腿 1e-14)、能量高于 double floor 2–4×,原因未明 [M:2026-11-15_molink_plumed_more];两个全蛋白 group 与 PLUMED 数值不一致,已排除出匹配对照 [M:STATUS.md]。

## 3 Execution-plan compilation (KERNELCRAFT)

### 3.1 IR and legality(同 v0;补一句)

Verifier R-01…R-09, 55/55 checks, 11/11 defect injections [M: batch5]。Fusion legality FL-1…FL-4 with rule-cited rejection [M: v1_2]。RMSD observer kept as separate reduction stage — the compiler demonstrates knowing where to stop。

*Scope note (v2)*: V1 compiles only the substrate's built-in kernels; operators from external frameworks (JAX, OpenMM-native) enter the compiled region only via the V3 plugin contract. Which cross-framework pairs to fuse and which to merely schedule is a positioning decision — argued in §6 with the measured rationale.

### 3.2 Lowering and execution(v1 重写)

**Template lowering.** Shared-gather geometric CV families (batched distance/contact), chain-fused VV kick∘drift; fallback to unfused on table miss; energies/records bitwise-identical, forces ≤ 3.3e-16 [M: v1_1]。

**Fused execution.** Op codes, topological group contraction, per-instance trace reconciliation; identity vs unfused ≤ 2.7e-15 including per-operator energy components [M: v1_3]。

**CUDA-graph executor** [M: v1_4]. Launches go to a switchable stream (default 0 replicates B1). Because slot-swapping at each step end (epoch t → t+1) changes pointers baked into kernel nodes by value, one graph is captured per swap phase (period P = 2). Two paths: *instantiate* (one exec per phase, launched round-robin) and *update* (single exec, `cudaGraphExecUpdate` at phase switch; topology change is an error). The one-sync-per-step discipline and device-guard checks are retained under replay: guards still fire and safely stop (out-of-bounds group index during replay → `KC_ERR_INDEX`, library remains usable afterwards). Graph vs ordinary launch: bitwise identical on unfused plans; ≤ 1.3e-16 (records) / 5.3e-17 (final state) on fused 32-CV plans; graph node count equals the plan's kernel count on every phase (capture is complete — no missed or extra launches) [M: v1_4 identity tests]。

**Memory planner** [M: v1_5]. Liveness intervals are computed on the *post-fusion dispatch table* (boot and step phases), not on the abstract IR; a greedy allocator (largest-first, 256 B / 16 B alignment) assigns arena offsets; an independent verifier re-derives intervals from the dispatch table and rejects any overlap of co-addressed live slots (KC-E002) before any CUDA call. The planner merges the @t/@t+1 slot pairs for forces and velocities (each dies where the other is born) and correctly *refuses* to merge positions (same-node read-old/write-new, plus an observer reading positions@t after positions@t+1 exists) — a legality decision of the same character as fusion rejection. Identity: planned vs per-slot allocation bitwise identical on records; ≤ 5.3e-17 final state. Allocations collapse 19–99 → 1; requested bytes −28%; measured device memory −47% at N=110,592 (34 → 18 MiB, page-granularity effect) [M: v1_5]。

**Cost model** [M: v1_6]. Per-machine calibration (seconds) fits `t_kernel = max(t_launch, t0 + c·w)` per kernel family by piecewise-linear microbenchmarks with check points (two-point linear extrapolation below the smallest calibration point caused a real mis-selection on RTX 5090 — small contacts — fixed by multi-point calibration and re-validated; a methodological finding worth one paragraph). Kernel resources (registers, spill, shared memory, resident blocks) are read from the compiled binary; any lowering with local spill or zero residency is infeasible. Selection: greedy pairwise merging + beam search over subgroup partitions; each subgroup chooses among unfused / three-stage batch / single-block lowering; decisions and per-option predicted times are written into the plan (explain-plan). All kernels in V1 measured 14–66 registers/thread, no spill — so the "reject by spill" path is exercised only in unit tests with synthetic constants; stated honestly.

## 4 Verification methodology(v1 补全为四道 gate 的表)

| Transformation | Gate | Worst deviation | Evidence |
|---|---|---|---|
| template instantiation | vs unfused | energies/records bitwise; forces 3.3e-16 | v1_1 |
| fusion (fixed plan) | vs B1 | 2.7e-15 (records + per-operator energy) | v1_3 |
| fusion (cost-model plan) | vs B1 | 2.7e-15 records / 3.1e-16 state | v1_6 |
| CUDA graph (both paths) | vs ordinary launch | bitwise (unfused); 1.3e-16 (fused 32cv) | v1_4 |
| memory plan | vs per-slot | bitwise (records); 5.3e-17 (state) | v1_5 |
| static verifier | defect injection | 11/11 detected | batch5 |
| oracle / cross-engine | CPU oracle / OpenMM 8.6.1 Reference | 2.7e-15 / 4.3e-15 | batch3 / batch5 |

Tolerance policy versioned with calibration history (`tolerance/kernelcraft-v1/base.json` 0.4.0); plan layer byte-reproducible under fixed constants; long-trajectory (2200-step) final-state deviations (≤4.5e-11 K-series; 1e-5 on strong-bias negative controls) are reported as chaotic divergence, with bitwise/tolerance-level identity carried by the gate tests instead [M: v1_7]。

## 5 Evaluation

### 5.1 Flagship: one host, three regimes + incumbent(openmm-ES 增强采样,DHFR 23,558 原子,RTX 5090;对方报告)

| Regime | Integration cost | End-to-end(WT-MetaD 2D φ/ψ) | Per-step CV overhead | Numerics |
|---|---|---|---|---|
| TorchScript(TorchForce) | 重写为 TorchScript | — | +0.26 ms/step(多 group) | 对拍基线 |
| openmm-plumed(业界现状) | PLUMED 输入 + 线程调优 | 579 ns/day(8 线程;coordination 410 @16) | +0.14–0.19 ms/step | 定义略异(switch 拉长,注明) |
| Contract-integrated, unfused | module manifest | **1098 ns/day(1.90× 环内;whole Job 中位 840)** | +0.004–0.077 ms/step | vs plumed driver:E 9.1e-11 / F ≤ 6.6e-6 |
| + compiled & fused(KC) | 同上 | `TODO[2b]` | `TODO[2b]` | identity gate `TODO[2b]` |

第 4 行仍是全文最关键空格,且动机比 v0 更硬:对面 STATUS 明言其 "Native CUDA Graph replay and a general CV-graph compiler remain unimplemented"——**2b 填的正是这个已被生产链路确认存在的缺位**。措辞纪律:第 4 行数字在 OpenMM 宿主内测,不能与 §5.3 自带执行器数字混用;PLUMED 对照沿用对方实验的定义与脚注(§2.3)。

### 5.2 Setup

Workloads: grid systems (0.4 nm spacing, PBC), bonds + cutoff LJ (1.0 nm) + velocity Verlet; K0/K2/K8/K32 = 0/2/8/32 GPU-local CVs; N = 1000 / 4096; negative controls S256 (one 256×256 contact + 15 tiny 8×8) and L256 (one large contact only) [M: v1_7]。Machines: RTX 2080 Ti (sm_75) and RTX 5090 (sm_120); per-architecture kernels (also built for sm_86/89, unmeasured — no machine access). Protocol: 200 warm-up + 2000 timed steps × 3 repeats; **B1–B5 interleaved within each workload, order rotated per repeat** (a monotone ~3% drift seen in sequential runs motivated this; interleaving eliminated it), GPU clock/temperature/power sampled before each run [M: v1_7]。All fusion choices in the ablation are the cost model's own output — the compiler's plans, not hand-picked configurations.

### 5.3 Ablation B1–B5(v1 主表)

p50 ms, median of 3 repeats [M: v1_7_ablation/summary_*.md]:

| Load | GPU | B1 | B2 graph | B3 fusion | B4 fus+graph | B5 +planner | B4/B1 |
|---|---|---|---|---|---|---|---|
| K32 N=1000 | 2080 Ti | 0.655 | 0.626 | 0.317 | 0.312 | 0.311 | **2.10×** |
| | 5090 | 0.357 | 0.345 | 0.130 | 0.128 | 0.128 | **2.78×** |
| K8 N=1000 | 2080 Ti | 0.384 | 0.372 | 0.311 | 0.306 | 0.306 | 1.25× |
| | 5090 | 0.175 | 0.171 | 0.127 | 0.126 | 0.126 | 1.39× |
| K32 N=4096 | 2080 Ti | 3.593 | 3.564 | 3.245 | 3.240 | 3.240 | 1.11× |
| | 5090 | 1.316 | 1.304 | 1.089 | 1.088 | 1.088 | 1.21× |
| K0 both N | both | — | — | — | — | — | 1.00–1.02× |
| S256 N=4096 | 2080 Ti | 0.533 | 0.510 | 0.238 | 0.233 | 0.232 | 2.29× |
| | 5090 | 0.296 | 0.287 | 0.146 | 0.144 | 0.153 | 2.05× |
| L256 N=4096 | 2080 Ti | 0.239 | 0.234 | 0.237 | 0.232 | 0.233 | 1.03× |
| | 5090 | 0.102 | 0.100 | 0.101 | 0.099 | 0.102 | 1.02× |

Decomposition [M: v1_7]:
- **Graph (B2/B1): 1.00–1.05× everywhere; B4/B3 ≤ 1.02×.** Under one-sync-per-step, graph replay removes only CPU launch overhead. Interpretation (not directly profiled): composition's marginal cost is kernel execution + inter-kernel gaps, i.e. Q1's answer — replay alone leaves the intermediate global-memory traffic in place.
- **Fusion (B3/B1) is the whole effect**: 2.07×/2.75× (K32 N=1000), 2.24×/2.04× (S256), decaying with LJ share to 1.11×/1.21× (N=4096). Kernels/step 91→12 (K32), 73→11 (S256).
- **Memory planner (B5/B4)**: allocation bytes −27% (N=1000, 216→157 kB) / −28% (N=4096, 885→640 kB) / −18% (S256); measured device memory −47% at N=110,592 [M: v1_5]. Speed neutral on 2080 Ti (±0.3%); **on RTX 5090, S256/L256 regress 2–6% (3 repeats, consistent) — unexplained** (hypothesis: arena layout sharing cache lines with atomically-accumulated buffers; no discriminating experiment run). Reported as-is; K-series unaffected.

### 5.4 Negative example and cost-model accuracy

- All-single-block fusion on skew workloads: **18×/35× slower than B1** (2080 Ti, S256/S512), **21×/56×** (5090); cost model rejects on both, keeps three-stage batch boundaries [M: v1_6]。
- L256 (one large CV only): cost model keeps it unfused entirely — B3 ≈ B1 (1.03×/1.02×); single-block was predicted 8 ms vs 245 µs unfused. The system's default answer to "should this fuse?" can be *no* [M: v1_6, v1_7]。
- Plan quality: across 12 workload×machine groups, cost-model plan ÷ measured-fastest ≤ 1.003; four CV compositions produce four distinct plans (also enforced by unit test) [M: v1_6 修正后正式验证; v1_7]。
- Prediction accuracy: K-series increments within ±5%; single-block negative under-predicted ~13% (atomic-contention-dependent timings are not a single function of w). Calibration lesson: two-point linear fits mis-extrapolated below the smallest calibration point on 5090 (small contacts) — multi-point piecewise-linear calibration with check points fixed it; selection flipped correctly after re-calibration [M: v1_6]。

### 5.5 One-time costs and amortization [M: v1_7]

K32 N=1000 compilation: IR build 4 ms + candidate/cost selection 273 ms (2080 Ti; 97 ms on 5090; 16-member beam dominates) + lowering 2 ms + graph capture/instantiate 0.11 ms → ≈0.28 s / 0.10 s one-shot. B4 saves 0.343 / 0.229 ms per step → **break-even ≈810 / 445 steps**; first-step wall clock equals steady state (no warm-up spike). Cost-model calibration is per-machine, once, seconds.

### 5.6 Generality cases

- openmm-ES (force path): **integrated as the production leg** — 16+ CV families, static/MetaD/OPES/eABF bias on the common runtime, 148–150 module tests; end-to-end WT-MetaD 1.90×/2.54× loop throughput vs thread-tuned openmm-plumed; direct plumed-driver parity E 9.1e-11 / F ≤ 6.6e-6 [M,对方报告:STATUS.md 及上列实验]。
- JAXPBSA (observer path, **integrated & measured**, 2026-11-16): the module enters through the lagged-observer contract (`molink/observer/`, 58 tests; molink suite 125 passed) with zero changes to the module's own code; per-frame output is bitwise identical to its synchronous path (20 columns, S4 23,847 atoms, incl. flag branch); on RTX 5090 (200k steps × 3, no MPS) the contract path's MD overhead is indistinguishable from the module's own async reporter (9.95% vs 9.86% at a 5,000-step interval; 1.77% vs 1.44% at 25,000; latency ~0.085 s both), and the resident worker pool removes the second-reporter rebuild (13.7 s → 0.00 s) [M: acceptance §1–§9; PoC RESULTS §6–§7]。Remaining, reported as such: official connector consolidation (~420 glue lines → runtime + ~30-line entry) has no settled file home [HANDOFF §3.4]; the HamiltonianIR admission loop for this first case is `TODO[H1]` (§2.0); the MPS-shares comparison (A3-MPS) is prepared but not run. This case does not gate §5.3。

### 5.7 What we could not measure(honesty 小节,建议保留为独立小节)

- **DRAM bytes**: `ncu` returns `ERR_NVGPUCTRPERM` on both machines (needs admin `NVreg_RestrictProfilingPermission=0`); we do not substitute model estimates [M: v1_7]。
- **Registers/spill**: instrumented for template kernels only (14–66 regs, no spill); unfused kernels not yet wired to `kc_kernel_info`。
- sm_86/sm_89 built but never run (no machine access).
- A3-MPS(sidecar 在 MPS daemon 下的资源占用对照):脚本已备、未跑(fulda 当日 benchmark);MOLINK observer 通路在 MPS 下从未实测——"MPS 下降到 ~4%"是从 JAXPBSA 自家 4090 的 async/MPS 数据推出的推断,只按推断写 [M: HANDOFF_2026-11-16 补记、§4;D: /home/ruigengji/JAXPBSA/RESULTS.md §18.23]。
- V1 acceptance vs RFC: 6 of 7 criteria met; the reporting criterion is partial for exactly the two items above [M: v1_7 验收对照表]。NVRTC lowering (the RFC's second lowering route) not implemented — stated in limitations; template instantiation sufficed for all V1 workloads.

## 6 Related work

**(同 v0;新增一条定位句)** Our graph finding sharpened the positioning: where engine work touts CUDA-graph replay as the remedy for many small kernels, our ablation shows replay alone recovers ≤5% in a per-step-synchronized MD step — the recoverable cost is intermediate traffic, which only fusion removes. This is the quantitative justification for a *compiler* rather than a *scheduler*.

**PLUMED 从"引用"升级为"实测对照"**:in production-like metadynamics the contract path sustains 1.90×–2.54× higher loop throughput than a thread-tuned openmm-plumed on the same GPU [M,对方报告]。与 openmm-ES 自身 manuscript 的分工也在此声明:对方论文覆盖 CV/bias 模块库与应用层;本文的 claim 落在 admission、substrate 合同、组合编译与验证方法学,其数字引用并标注来源。

**三层定位与跨框架边界(v2 新)**。The three layers carry deliberately separate claims: HamiltonianIR judges *whether declared physics composes* (self-consistency, double counting, implementation-equals-declaration), MOLINK owns *who runs where with which resources*, and the compiler owns *how a step's operators share the GPU*. Asked whether JAX's fusion and OpenMM's fusion could simply merge, the measured answer is no — and the reason sharpens the compiler-vs-scheduler boundary: the two frameworks' compilers cannot see each other's IR, and a sidecar module lives in its own process and CUDA context. For a low-frequency, large-computation observer (one ~85 ms PBSA frame per 5,000–25,000 steps, ~44 KB handoff, vs ~120 µs MD steps) the marginal cost is GPU time-sharing, not launch overhead — so the right decision is *schedule, don't fuse* (measured: contract path ≈ module's own async reporter, §5.6). Per-step small operators written in another framework (JAX CVs, biases, small MLPs) are the opposite case and are exactly what the V3 plugin contract exists to admit into the compiled region [D: RFC §0.1/§1.2/§11;解释基于 A3 实测数字,判据本身是设计决策,未逐项 profile]。

## 7 Limitations and outlook

Synthetic workloads for the compiler study; single GPU; no PME/constraints/neighbor rebuilds in the compiled region (V2); DRAM-byte and full register instrumentation blocked (permissions / wiring); sm_86/89 unmeasured; memory planner's 5090 regression unexplained; host-integration flagship row (§5.1 last row, `TODO[2b]`) pending the substrate bridge (RFC path B); NVRTC not implemented. Admission layer (v2): the admission–re-verify–retire loop has not yet been exercised end-to-end by a real external plugin — the first case (JAXPBSA, observable) needs an observable-specific invariance criterion, a multi-output plugin shape, and a registry/retire action before it can run (§2.0); MLP-class force plugins carry their own known gaps (fp64-calibrated thresholds, non-bitwise-deterministic GPU accumulation, single `energy_channel`, no zero-point check) [D: ADR 未确认 §5–§6]. Resource arbitration (MPS share / priority / interval chosen from measured cost, so a sidecar "eats only what MD leaves" and MD never stops) is the substrate's next scheduling responsibility; scope agreed in principle with the user, A3-MPS numbers pending. Outlook unchanged (V2 operators, λ workloads, JAX force modules as compilable front-end).

---

## 图表清单(v2 状态)

| 编号 | 内容 | 状态 |
|---|---|---|
| Fig.1 | 三层架构(准入 / 底座 / 编译器)+ 编译器内部 | 画(v2:按三层重画) |
| Fig.2 | 项目 × 合同轴矩阵 | 画(v2:JAXPBSA 行 = observer 通路已接入实测;准入列标 in-progress) |
| Fig.3 | K32 一步 IR 前后(91→12)+ RMSD 保留边 | 画(plan dumps 已有) |
| Fig.4 | K0→K32 曲线,B1/B2/B3/B4/B5,双卡 | **数据齐(v1_7)** |
| Fig.5 | 分解条形图:graph/fusion/planner 各自贡献 | **数据齐(v1_7)** |
| Fig.6 | speedup vs N 边界(2.10×→1.11×) | **数据齐(v1_7)** |
| Fig.7(新) | 负例:单 block 预测 vs 实测(8 ms vs 245 µs;18–56×) | **数据齐(v1_6)** |
| Fig.8(新) | 摊销曲线(0.28/0.10 s,810/445 步) | **数据齐(v1_7)** |
| Tab.1 | 旗舰表(四行:含 PLUMED 现状行) | 前三行数据齐;第 4 行(KC 融合)TODO[2b] |
| Tab.2 | 验证 gate 汇总(§4 表) | **齐** |
| Tab.3 | 消融主表(§5.3) | **齐** |
| Tab.4(新) | V1 验收对照(7 条:6 符合 1 部分) | **齐** |
| Tab.5(新) | observer 通路 A3 对照(两间隔 MD 开销、帧延迟、resident 二建、B8 构建) | **数据齐(a3_fulda.jsonl 等)** |

## 证据台账(v2)

| Claim | 证据 | 状态 |
|---|---|---|
| 35×/72× 接入开销;对拍 | 2026-11-03_perf_overview、2026-11-04_fulda_5090;openmm-ES M1 | M |
| WT-MetaD 端到端 1.90×/2.54×;whole Job 840 ns/day | openmm-ES 2026-11-05_metad_profile、2026-11-07_metad_coordination(对方报告) | M |
| 逐 CV 开销 vs PLUMED/TorchForce(RMSD/PATHMSD/group) | openmm-ES 2026-11-08_molink_rmsd、2026-11-11_molink_pathmsd、2026-11-14_molink_group_timing | M |
| hydration 邻居表闭环 2.44×、整步 1.42× | openmm-ES 2026-11-11_molink_neighbor_hydration | M |
| vs plumed driver 直连 E 9.1e-11 / F ≤ 6.6e-6 | openmm-ES 2026-11-14_molink_plumed_rmsd | M |
| Steinhardt Q ~1e-12 未解;两全蛋白 group 不一致(如实报) | openmm-ES 2026-11-15_molink_plumed_more、STATUS.md | M |
| B4/B1 2.10×/2.78×;B2 ≤1.05×;B3 主导 | 2026-11-15_v1_7_ablation | M |
| kernel 91→12 / 73→11 | v1_7(消融口径) | M |
| 负例 18–56× 被拒;L256 保持 unfused | 2026-11-15_v1_6_cost | M |
| cost 计划 ÷ 最快 ≤1.003(12 组);四种组合四种计划 | v1_6 修正后验证 | M |
| 身份 gate 五类(§4 表) | v1_1/3/4/5/6 各 identity 测试 | M |
| planner 字节 −18…−28%、实测 −47%(N=110592) | v1_5、v1_7 | M |
| 摊销 810/445 步;首步=稳态 | v1_7 | M |
| 测试 287 passed / 2 skipped(两台) | archive/handoffs/HANDOFF_2026-11-15(已封存) | M |
| 5090 上 B5 慢 2–6%(S256/L256) | v1_7 | M(如实报,未解释) |
| graph 解释(执行+间隙,非发射) | 由 B2≪B3 推出 | 解释,未逐项核实 |
| 旗舰表第 4 行(宿主内融合,§5.1 末行) | 路径 B | **TODO[2b]** |
| JAXPBSA observer 接入:20 列逐位相同(含 flag 分支);58 / 125 测试;模块代码零改动 | docs/archive/docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md §1–§8;experiments/2026-11-15_jaxpbsa_observer_poc/RESULTS.md §6 | M |
| A3(5090,无 MPS):开销 9.95%/1.77% vs 9.86%/1.44%;延迟 ~0.085 s | 验收 §9;experiments/2026-11-15_jaxpbsa_observer_acceptance/out/a3_fulda.jsonl | M |
| resident 二建 13.7 s → 0.00 s;B8 构建 29–41 s → 11.5 s | PoC RESULTS §7;out/a3_fulda_b8.jsonl、resident_*.json | M |
| 三层分工(准入 / 底座 / 编译器);HamiltonianIR 并入 244 passed | 用户 2026-11-16 原话(ADR 草稿);projects/README.md | D+M |
| JAXPBSA 过 HamiltonianIR 准入(observable 判据 / 插件形状 / 注册表) | ADR 草稿 未确认 §5(读代码推出,未运行) | **TODO[H1]** |
| 正式连接器收纳(~420 行 → runtime + ~30 行入口) | HANDOFF_2026-11-16 §3.4 | 待定(文件位置) |
| JAX/XLA 对照臂 | 未定 | TODO[决定] |
| DRAM bytes | 需管理员开计数器权限 | 受阻,如实写 |

## 填空顺序(v2)

1. **2b**:可融合模块组合挂 MOLINKForce、KC 编译,填 Tab.1 第 4 行——投稿前唯一的叙事级空格(archive/handoffs/HANDOFF_2026-11-15(已封存) §3.6 待决方向)。条件比 v0 设想好得多:对面模块库已 16+ CV 族(torsion/gyrate/RMSD/PATHMSD 都在),模板覆盖面大;且其 STATUS 明言 CV-graph compiler 未实现,2b = 补这个被生产链路确认存在的位。
2. **H1(v2 新)**:JAXPBSA 过 HamiltonianIR 准入——先补三缺口(observable 判据、多输出插件形状、注册表/停用动作),走通"准入 👉 接入 👉 拆掉"的第一例;完不成则 §2.0 保持"设计 + 已知缺口"表述,不影响主体。
3. **A3-MPS(v2 新)**:等 fulda 空闲,跑 MPS 30%/优先级 1 对照,补资源占用叙事的数字;配套:用户确认"资源占用要求"的范围(HANDOFF §3.1)。
4. JAX/XLA 臂:用户决定做不做;做则 §5.3 加一行、§1 措辞再收紧。
5. DRAM bytes:找管理员开 `NVreg_RestrictProfilingPermission=0` 后 ncu 补采(V1-7 脚本现成);采不到就保持 §5.7 现状,不影响投稿主体。
6. 图:Fig.1(三层)、Fig.2(矩阵)重画,Fig.4–8 数据全齐,可先出草图给用户看叙事是否成立。
