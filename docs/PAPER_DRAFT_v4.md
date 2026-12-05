# 论文草稿 v4(2026-11-26 补内容;v3 2026-11-22、v2 2026-11-17、v1 2026-11-15、v0 保留作记录)

> **2026-11-26 主线调整**：本文以 MOLINK 的模块契约与宿主运行时、KERNELCRAFT 的宿主内编译、可复用的 JAX 力模块为主要贡献。HamiltonianIR 用 JAXPBSA 展示观察模块的准入与退出。PTP1B 是 openmm-ES 的应用案例，本文引用 C2 算子对拍和完整作业的异步结果来说明底座的使用方式。DPA4 和 pair_mlp 的 JAX 结果进入摘要、贡献列表和主评估。

> **v3 → v4 补入(2026-11-26,对应 11-23…11-25 代码更新;证据:`experiments/2026-11-23_md2_torsion`、`2026-11-24_molink_async`、`2026-11-25_jaxmlp_base`、`2026-11-25_jaxmlp_fulda`;`docs/HANDOFF_2026-11-25.md`)**:
> ① **第一批真实 CV 算子进编译区**:二面角 + cos/sin(`cv_torsion_bias`,ABI 12,测试 342→352),接 openmm-ES PTP1B 的 20 个 C2 CV(48,652 原子)。5090:KERNELCRAFT 融合 +8.2…+9.3 µs/步,对 ost_geom_bias 0.8.15 +19.1、0.8.16 候选 +12.1、不融合 +102.4、OpenMM 原生 +439.0;融合计划与 ost_geom_bias 直接比能量差 8.9e-16、力完全相同(§3.4、§5.9)。
> ② **"按 spill 拒绝"第一次在真算子上发生**:双精度 cos/sin 的 kernel 带 40 字节栈帧,cost model 把这个 lowering 判为不可行(此前只在合成常数的单元测试里走过);用三角恒等式改写后 STACK 0(§3.2、§3.4)。
> ③ **MOLINKForce 异步执行**(`setAsyncExecution`,默认关):gather 留主流,模块 + scatter 走侧流,post-computation 汇合;开 / 关力与轨迹逐位相同(双卡,mixed + double)。5090 DHFR mixed 每步省 31.4 µs;openmm-ES 完整 PTP1B 作业循环吞吐 +8.3%、复合作业 +12.6%(对方报告)(§2.2、§2.4、§5.9)。
> ④ **JAX 作 MLP 底座**:通用导出 + 通用运行期模块,第二个模型只写适配器、工具与模块逐字不变;`JaxForce` + `molink run`;OpenMM 8.6.1 插件;shim 加 `cuCtxCreate_v4`。**DPA4 边压实**后 5090 上 JAX 版 5.12 对 DeepmdForce 5.05 ms/步(慢 1.4%,持平)。nsys:JAX 每次评估 1 个 CUDA graph、GPU 几乎不空等;DeepmdForce 逐个发射约 750 次、GPU 空等约 13%(§2.5、§5.1)。
> ⑤ **更正 v3 §6**:v3 写"大 MLP 宜接入调度、不宜重编译,JAX 路慢 2.8–5× 的原因是通用融合与边容量浪费"。压实后 JAX 路在 5090 上持平,所以原因是边容量浪费,不是融合;v3 这句按实测改正(§6)。2080 Ti 上压实版仍慢约 1.8 倍,原因未拆(180 无 nsys)。
> ⑥ **新发现的边界**:二面角挪不进 PTP1B 复合作业 P2——那里的二面角是 cvpath 的输入,在 ost_geom_bias 的 combine 内部要用,而 M-B 不允许模块互读 CV 输出;要挪除非 KERNELCRAFT 连 cvpath 一起算(收益上限推算 1–2%,建议先不做)(§7)。
> **仍然开着**:编译区域的端到端采样吞吐(`TODO[2c]`)、force 类准入类别(`TODO[H2]`)、CSE lowering(共享项只报告:二面角请求 20 / 唯一 8)、C1/C3/C4/C5 的算子(RMSD、接触、cvpath/pathmsd、水合)、A3-MPS、DRAM bytes、小体系(ala2)。
>
> **写法约定(本版起)**:Title–§7 为论文正文代稿,英文连贯行文;方括号引用(`[experiments/…]`、`[docs/…]`)是内部证据纪律(每个数字带出处),投稿时换成正式引用并删除本行。标注 "reported by the collaborating project" 的数字是对方项目实测,本文引用不占有。"---" 之后的图表清单 / 证据台账 / 填空顺序是工作台账,不属于正文。
>
> **v2 → v3 实质变化(2026-11-22,对应 11-18…11-22 代码大更新)**:① TODO[2b] 填掉——编译器进真 OpenMM 宿主并实测(§3.3、§5.8、Tab.1 行 4);② M-D 第二段 D1–D6:注册表 / FL-5 黑盒 / CSE / 三方选择 / 自跑 benchmark;③ TODO[H1] 填掉——准入→登记→运行→退出→再跑被拒,S4 端到端(§2.0);并更正 v2 的错误推断(平移门);④ runtime 层入稿(R1/R2 提取 + 回归 + openmm-ES 生产采用);⑤ DPA4/MLP 双路诚实数字;⑥ M-B 多模块;⑦ openmm-ES 侧优化数字(对方报告)。仍然开着:TODO[2c](行 4 端到端 ns/day)、TODO[H2](force 准入类别)、CSE lowering、A3-MPS、DRAM bytes、JAX 小 CV 臂、M-B 5090/性能。
> 规矩不变:每个数字带证据路径;推断一律标 "(interpretation)";对方数字一律标 "collaborating project"。
>
> **项目分工**：openmm-ES 的稿件负责 CV/bias 模块库、增强采样工作流和 PTP1B 应用。本文引用这些应用结果，并评价 MOLINK 的准入、宿主运行时、组合编译和可复用 JAX 力模块。

---

## Title (candidates)

1. Admission, Integration, Composition: a Three-Layer Infrastructure for Composable Molecular Simulation
2. The Compiler Knows When Not to Compile: Admission, Integration, and Cost-Constrained Composition for Molecular Simulation
3. Modules Stay Independent, the Compiler Pays for Composition: a Three-Layer Infrastructure for Molecular Simulation
4. Fusion, Not Graphs: Physics-Constrained Compilation of Composable Molecular Simulation Steps
5. Contract-Based Module Integration and Physics-Constrained Execution Compilation for Composable Molecular Simulation

## Abstract

MOLINK integrates independently implemented forces and observables into OpenMM through a shared module contract and runtime. The runtime manages device buffers, parameter updates, and checkpointing. HamiltonianIR checks declared physical semantics and manages plugin admission, while KERNELCRAFT compiles eligible force regions and selects among fused, unfused, and host-native execution. On DHFR with 32 distance and contact collective variables, compilation reduces the added cost on an RTX 5090 from 254.1 to 18.5 µs per step relative to unfused execution through the same module. At two variables, the selector chooses OpenMM-native forces. A shared JAX exporter and runtime load both a pair potential MLP and DPA4 through the same Force interface. On a 306-atom water system, compacting OpenMM's neighbor list reduces DPA4 step time on the RTX 5090 from 14.34 to 5.12 ms, compared with 5.05 ms for DeepmdForce under the same protocol. The compacted route remains slower in the available RTX 2080 Ti measurements. An online MM-PBSA observer exercises the admission and retirement workflow and reproduces the synchronous analysis output bitwise under the tested conditions. Together, these cases evaluate when the runtime can reuse a compiled force region, an independently compiled model, or a sidecar analysis.

## 1 Introduction

A molecular simulation may compute a learned potential every step, update a history-dependent bias at segment boundaries, and analyze selected frames in a separate worker. Each of these modules needs an execution interface that specifies when inputs are available, who owns the buffers and state, and how results enter the simulation. The cost of these operations can be significant when the algorithm itself is inexpensive. Adding multiple modules can also introduce repeated coordinate gathers, neighbor-list conversions, and synchronization [docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md §3].

MOLINK provides a common execution interface for these cases. HamiltonianIR checks declared physical semantics and tracks the admission and retirement of plugins. The MOLINK contract describes inputs, placement, and timing, and the runtime provides the OpenMM bindings and job lifecycle. KERNELCRAFT compiles regions with known numerical operations and effects. It compares fused, unfused, and host-native execution and can measure the candidates in OpenMM when cost information is incomplete. Independently compiled JAX models use the same force interface and retain their own compilation pipeline (§2.5).

We evaluate three contributions.

1. A shared module contract and runtime for forces, periodic updates, and observers. We verify module composition, parameter updates, and checkpoint behavior in OpenMM. An online MM-PBSA observer exercises admission, execution, and retirement in HamiltonianIR (§2 and §4).
2. A compiler for eligible force regions with legality checks, numerical comparison against an unfused or host reference, and measured backend selection. Standalone ablations isolate the effects of fusion, CUDA Graph replay, and memory planning. The DHFR benchmarks quantify the cost of those compiled regions inside OpenMM (§3 and §5.2–§5.8).
3. A reusable JAX force path with a shared exporter and runtime for two models. We evaluate the effect of neighbor-list compaction and compare DPA4 against DeepmdForce, including measurements on two GPU generations and a matched timing and profiling comparison on the RTX 5090 (§2.5 and §5.1).

The openmm-ES project provides an application example of the same runtime for enhanced sampling (§5.9). Its CV definitions, sampling workflow, and PTP1B application results are attributed to that project.

## 2 The three-layer substrate: admission, contract, execution

The three layers own different IRs with similar names and disjoint jobs. HamiltonianIR's IR is the Hamiltonian itself — terms, units, λ — and it decides whether declared physics can compose. MOLINK's IR is a scheduling graph over tasks, edges, and buffers with read-write legality, and it decides who runs, when, in which process, with which resources. KERNELCRAFT's IR is the step IR (levels L1–L4), and it decides how one step's operators share the GPU. None duplicates another. Conventions are pinned once: physical constants follow measured OpenMM values (two unit charges 1 nm apart measure 138.93545764438198 kJ/mol on both OpenMM 8.5.2 and 8.6.1 Reference platforms) [docs/ADR_2026-11-16 §3], and naming, directory layout, manifest format, and error-code prefixes follow MOLINK.

### 2.1 Physical admission (HamiltonianIR)

The admission layer answers a question the other two do not: physically, can this compose? Its object is the Hamiltonian-level declaration, not the schedule. A plugin states which Hamiltonian terms it replaces or adds, in what units, with what claims; the layer checks self-consistency, double counting, silent omission, and that what runs matches what was declared. Admission proceeds in three stages — declaration, static audit, black-box execution checks — and a check-once policy keyed on five identity classes (physical definition; algorithm implementation — code, weights, dependencies; compilation conditions; validation scope; dynamic inputs, which are only evaluated, never re-admitted) decides when a plugin must be re-checked. The lifecycle runs admit → compose → execute → change-detection → re-verify → replace-or-retire, with declarations, implementation identities, and evidence retained after retirement so past combinations remain interpretable [physics/hamiltonianir/docs/PROJECT_DESIGN.md §3–§8; ADR-006, ADR-007].

The loop has now been exercised end-to-end on a real external module, and the exercise corrected one of our own predictions. We had inferred, from a design document's phrase that "the grid does not move", that a grid-fixed observable such as MM-PBSA could not pass the translation-invariance gate. Measurement said otherwise: the module recenters the solute's center of mass onto the grid every frame, so a rigid translation is subtracted exactly in fp64 before the fp32 solver sees it — after translations up to 1 Å in two directions, all eleven energy and SASA fields are bitwise unchanged and margin fields move at most 1.4e-14 relatively [experiments/2026-11-18_h1_jaxpbsa_admission_probe, H1-1]. The end-to-end run on S4 (2,387-atom solute subset, 2080 Ti) then proceeds: the JAXPBSA declaration (eighteen analysis fields plus a text flag column) is admitted in 14.9–19 s with seven static checks and four oracle checks passing, the oracle's prescribed translation of (0.137, −0.211, 0.061) nm producing a maximum relative change of 3.8e-15 against the 1e-10 gate; the module runs through the observer contract twice — once with the admission block, once without — and the two runs agree bitwise across all twenty-one output columns; after retirement, a third run exits with code 2 and the registry's error HI-PLG-008, writing no results, with history recording admitted → retired [same experiment, H1-3/H1-6]. One methodological finding deserves a sentence: the first A/B comparison disagreed at ~1e-3, and the discriminating check was not in our code at all — OpenMM's CUDA platform leaves DeterministicForces off by default, so the two MD trajectories themselves differed; enabling it made the disagreement vanish, and admission-side comparison now always enables it. Three operational gaps remain and are reported as such: the admission entry and the run entry are not automatically cross-checked against the same declaration; file paths generated at runtime can be misjudged by identity comparison; and manifest edits after admission are not re-compared. Force-class plugins have no admission category yet — MLP potentials can pass the substrate but not the gate (§7).

### 2.2 The module contract, substrate, and runtime (MOLINK)

The contract is declarative. A module ships a manifest stating what it computes and what it requires, along four axes: kind (force / observer), timing (same-step / lagged / segment-boundary), placement (in-process / sidecar), and framework (C ABI / JAX worker). Three classes of information stay separate: capabilities are fixed in the manifest at release time, instance configuration at creation, and per-binding state at each evaluation [docs/CONTRACT_v0.2 §3; docs/PROJECT_POSITIONING §4.2]. A single validator dispatches on version × kind: the v0.1 force path is preserved verbatim, while v0.2 adds the three-kind combination table, including timing and lifecycle validation for segment-boundary periodic updates; the observer combination delegates to its own validator, currently locked to lagged + sidecar [molink/manifest.py; docs/HANDOFF_2026-11-18].

Beneath the contract sits a job runtime that methods previously rebuilt for themselves. It was extracted, file by file with sha256 provenance, from the collaborating project's production code: transport and state storage, the segment loop with strict and asynchronous modes, sidecar workers with backpressure, multi-walker coordination, trajectory and statistics handling [molink/runtime/EXTRACTION.md]. Its regression suite is the interesting part: kill-and-restart and rollback protocol tests, bitwise strict-equals-local equivalence, checkpoint-restart reproducing colvar and bias-version streams verbatim, crash replay delivering each sample exactly once, and a backpressure test bounding peak queued rounds at eight with a negative control [tests/runtime]. The unified entry point `molink run` dispatches by declared kind — segment loops for periodic updates (in-process or sidecar), the observer reporter for lagged analyses, and force providers through the adapter of §2.4. The runtime's first production consumer is its own origin: the collaborating project's runners are now subclasses of these modules (reported by the collaborating project). The full molink suite passes 191 tests. The observer channel remains socketpair-based by deliberate deferral; the replacement seam is preserved.

The host Force gained one execution option that changes no number in this paper except wall clock. By default a MOLINKForce runs its chain — coordinate gather, every module, force scatter — serially, behind the host's own force computation. With `setAsyncExecution` enabled the gather stays on the main stream ahead of the fork, the modules and the scatter run on a non-blocking side stream, and a post-computation hook joins the result back by integer atomic addition into the host's force buffer; a private 64-bit fixed-point force buffer and an energy buffer per Force carry the side stream's output [docs/MOLINK_ASYNC_EXECUTION_DESIGN.md]. Forces are bitwise identical with the option on and off — initial, per-group, after parameter changes, after checkpoint reload — and so are 200-step trajectories and a checkpoint-reload-plus-100-step continuation, on both GPUs in mixed and double precision, on a merged Force carrying the compiler module and the production library plus a second compiler Force; MOLINK-only group energies differ by 0 ulp [experiments/2026-11-24_molink_async §1]. Two defects surfaced only because the gate was bitwise, and both are instructive. The private energy buffer was sized at kernel initialization from a buffer OpenMM had not yet allocated, so it read four bytes; in double precision the upper half was never cleared and the energy accumulated across evaluations (2×, 3×, …). And with the gather on the side stream, trajectories diverged from the synchronous ones only after a checkpoint reload that happened to undo an atom reordering — the first evaluation after the reload handed the modules coordinates differing in the last one or two bits, float-rounding scale — reproduced with a plain harmonic restraint module and therefore not a property of either real module; moving the gather to the main stream before the fork made it disappear. Which host-side step rewrites the gathered data was not traced.

### 2.3 Enhanced-sampling modules in openmm-ES

The openmm-ES project uses the in-process force contract for a CV/bias module library spanning sixteen-plus CV families — distances, angles, torsions, group centers, combinations, coordination and contacts, RMSD variants, radius of gyration, hydration, path MSD, Steinhardt orders — with harmonic, metadynamics, OPES, and eABF biases sharing one runtime [collaborating project: openmm-ES STATUS]. Parity checking was upgraded to direct comparison against the plumed driver: RMSD and path-MSD energies agree to 9.1e-11 and forces to 6.6e-6 once both sides are aligned to the float32 coordinates the modules actually see, and group periodic-boundary chaining agrees across three legs including chains longer than half the box [collaborating project: experiments/2026-11-14_molink_plumed_rmsd, 2026-11-14_molink_group_timing]. The library's internals have continued to improve on their own — a q6 rewrite (CSR ordering, two centers per warp) cut that CV from 745 to about 200 µs/step and the complex workload's median step from 1082 to 535 µs on RTX 5090, a boundary-readout fix cut one read from 225 to 18 ms — numbers we cite as the collaborating project's and rest no claims on [reported by the collaborating project; not independently verified].

### 2.4 Observer and force composition

The observer path now carries its first production tenant end-to-end. A JAX-based online MM-PBSA analysis enters through the lagged-observer contract with zero changes to its own code; per-frame output is bitwise identical to its synchronous path across twenty columns including a flag branch, and across 200,000-step runs (RTX 5090, three repeats, no MPS) its MD overhead is indistinguishable from the module's own asynchronous reporter — 9.95% vs 9.86% at 5,000-step intervals, 1.77% vs 1.44% at 25,000, frame latency about 0.085 s on both sides. A resident worker pool makes the second reporter's construction free (13.7 s → 0.00 s), and a persistent-compilation fix cut first construction from 29–41 s to 11.5 s [experiments/2026-11-15_jaxpbsa_observer_poc RESULTS §6–§7; docs/archive ACCEPTANCE §9; a3_fulda*.jsonl, resident_*.json]. The honest footnote: under MPS the MOLINK path has not been measured; the expectation that it tracks the async reporter's improvement is inference from the module's own 4090 data.

Composition itself has a measured anatomy. Each additional module-bearing Force costs about 18 µs/step and each duplicated neighbor table about 16 µs, both growing linearly — which is the cost the multi-module Force exists to remove: sharing the coordinate gather, force scatter, and neighbor tables across modules on one Force recovers those 16 µs per deduplicated table and about 3 µs per module [experiments/2026-11-20_mb_step0_kforce, mb_impl]. The real-composition smoke test puts the two worlds on one Force: the compiler's plan module and the production CV/bias library (eleven CVs, two neighbor tables) produce energies and forces bitwise identical to running them on separate Forces, in mixed and double precision, across initial, post-dynamics, parameter-change, checkpoint-reload, and continued-dynamics configurations — with both modules' parameter changes taking effect at the next force evaluation [experiments/2026-11-22_mb_real_multimodule].

On DHFR, the estimated savings from capturing only the MOLINK launches were about 2 µs per step, under 1.5% of the measured step time [experiments/2026-11-20_ma_launch_share]. The asynchronous execution option in §2.2 overlaps the module chain with the host's force work. For the DHFR test with the compiled region and CV/bias library on a shared Force, step time fell from 520.0 to 488.6 µs on an RTX 5090 in mixed precision and by 17 µs on an RTX 2080 Ti. In double precision the measured savings were about 300 µs on both GPUs. On the RTX 2080 Ti, the high-priority stream and the removal of a 1.17 MB buffer clear increased the mixed-precision saving to 87.8 µs per step. The openmm-ES tests on RTX 5090 found no effect from changing stream priority [experiments/2026-11-24_molink_async §1 and §1c–§1d]. Application-level timing is reported in §5.9.

### 2.5 Reusable JAX force modules

The JAX interface exports an energy function to StableHLO with static shapes and obtains forces by automatic differentiation. A model can consume positions, box vectors, and global parameters directly, or accept a compacted list of pairs with minimum-image displacements. The runtime loads the compiled PJRT artifact and checks its signature, atom count, periodicity, parameter bindings, and GPU architecture. JaxForce constructs the OpenMM Force from artifact metadata. The same interface runs DPA4 and a pair potential MLP through molink run. Adding the second model required a model adapter and reused the exporter, module, and build script byte for byte [experiments/2026-11-25_jaxmlp_base/RESULTS.md §0–§3 and §6].

The `openmm_force` adapter also runs the existing DeepmdForce plugin through the same job entry point. The native-plugin route was exercised for 400 steps and in a checkpoint continuation [experiments/2026-11-19_dpa4_molink_run/RESULTS.md]. For the JAX route, the OpenMM 8.6.1 build uses the same plugin source as 8.5.2. Extending the primary-context shim to handle `cuCtxCreate_v4` reduced `pair_mlp` step time on 8.6.1 from 8.73 to 1.22 ms in the tested setup [experiments/2026-11-25_jaxmlp_base/RESULTS.md §7–§8]. The DPA4 benchmarks in §5.1 quantify the effect of shape and GPU execution on the cost of this interface.

## 3 Execution-plan compilation (KERNELCRAFT)

### 3.1 IR and legality

The step IR and its verifier carry the compilation's correctness claims: nine rule families R-01…R-09 pass 55 checks and detect all 11 injected defects [experiments batch5]. Fusion legality is stated as four rules, FL-1…FL-4, each rejection citing its rule [v1_2]; this version adds FL-5, the black-box boundary: an operator that does not declare its effects is treated as opaque, fusion candidates are cut at opaque nodes, groups spanning them are rejected with the reason written into the plan, and the plan gains an `opaque` section naming what did not participate. This is the legality semantics under which external operators will later enter the compiled region. The compiler also demonstrates knowing where to stop on its own: an RMSD observer is kept as a separate reduction stage rather than fused into the force stream.

### 3.2 The standalone pipeline

Template lowering covers the shared-gather geometric families — batched distances and contacts — and the chain-fused velocity-Verlet kick-and-drift, falling back to unfused execution on a table miss; energies and records are bitwise identical to unfused execution and forces agree to 3.3e-16 [v1_1]. Fused execution adds op codes, topological group contraction, and per-instance trace reconciliation, with identity against unfused execution at 2.7e-15 including per-operator energy components [v1_3]. The CUDA-graph executor directs launches to a switchable stream and captures one graph per slot-swap phase (period 2), offering both instantiate (one execution per phase, round-robin) and update (single execution re-bound at phase switch); the one-synchronization-per-step discipline and device-guard checks survive replay — an out-of-bounds group index injected during replay still fires, stops safely, and leaves the library usable. Replay is bitwise identical on unfused plans and within 1.3e-16 of ordinary launch on fused 32-CV plans, with the graph's node count equal to the plan's kernel count on every phase, so capture is complete [v1_4]. The memory planner computes liveness on the post-fusion dispatch table rather than the abstract IR, assigns arena offsets greedily with an independent verifier rejecting any overlap of co-addressed live slots before any CUDA call, merges the force and velocity slot pairs whose lifetimes abut — and correctly refuses to merge positions, where a same-node read-old/write-new and a lagging observer make the merge illegal; a refusal of the same character as fusion rejection. Planning collapses 19–99 allocations to one, cuts requested bytes by 28%, and measured device memory by 47% at N=110,592 [v1_5]. The cost model calibrates per machine in seconds, fitting piecewise-linear kernel-time curves with check points — a two-point linear extrapolation below the smallest calibration point once caused a real mis-selection on RTX 5090, caught and fixed by multi-point calibration; kernel resource counters are read from the binary so any lowering with register spill or zero residency is infeasible; selection combines greedy pairwise merging with a beam search over subgroup partitions and writes its per-option predictions into the plan. All kernels in the standalone study measured 14–66 registers with no spill, so there the reject-by-spill path is exercised only by unit tests with synthetic constants — stated plainly [v1_6]; §3.4 recounts it firing on a real operator.

### 3.3 The host seam and three-way selection

The compiler enters the production host as a module, not a fork. A single new entry point (`kc_exec_forces`, ABI 11, additive) replays a compiled launch table on a caller-provided stream — no looping, no slot swapping, no host synchronization — and the force region is simply the lowered plan's boot force block plus the energy reduction, with bias parameters bound to Context global parameters. Wrapped as a MOLINK C ABI module, the plan is checked at creation against atom count, periodicity, and parameter names, and each evaluation performs parameter updates, float-to-double coordinate conversion, the launch table, the reverse force conversion, and a device-to-device energy copy, never synchronizing the host [docs/KERNELCRAFT_OPENMM_SEAM_DESIGN; experiments/2026-11-20_md_force_region §0]. Verification inside the host needs a different gate than the standalone executor's bitwise identity, because the module sees float coordinates while the reference runs in double; the energy criterion is therefore the first-order rounding bound |dE| ≤ √3·δx·Σ‖F_i‖ with δx = 2⁻²⁴·max|x|, and the force criterion twice the mixed-versus-double noise. All ten configurations pass on both GPUs (|dE| at most 1.4% of its bound; force ratios 0.94–1.02), setParameter changes take effect at the next force evaluation, and checkpoint reload changes nothing. Two earlier criterion drafts failed for instructive reasons — per-component ratios amplifying near-zero noise samples to 24–321×, and single-configuration noise estimates jittering — and the episode is reported as methodology, sibling to the calibration lesson of §3.2 [same experiment §2].

Selection is now a three-way, measured decision. An operator registry gives each operator a fusion type, bindable parameters, a cost family, an oracle, and shared-term declarations; operators that declare no effects are the FL-5 black boxes. Common-subexpression identification reports shared point, pair, and switch terms keyed by semantic parameter tuples rather than hashes (on one workload: 72 pair requests, 65 unique), aligned with the collaborating project's planning-report format [experiments/2026-11-22_md2_foundation D2–D3]. The cost model then chooses among three backends — fused, unfused, or a caller-supplied alternative such as the host's native path — charging the module's fixed overhead (gather/scatter, two precision conversions, force zeroing, energy reduction, about 8–12 µs depending on machine) against the region's predicted time; when calibration or alternative-cost information is missing, it benchmarks the candidates itself, in OpenMM when given a harness, and writes what it measured and why into the plan's explain section and the module's creation log. Machine identity for calibration caching is compared field by field — GPU name, SM count, compute capability, driver, ABI — never by hash. Two properties hold the foundation together: 78 baseline plan dumps are byte-identical before and after the change (apart from the new CSE section), and the test suite grew from 300 to 342 [same experiment §0–§2].

### 3.4 The first real CV family: torsion and its trigonometric companions

The registry earns its keep when an operator arrives from outside. The collaborating project's production configurations are built from torsions combined with cos and sin of multiples of the angle, defined by their physics contract: the torsion in (−π, π] with PLUMED's sign convention, the trig function s = c·f(n·(φ − x0)), and a harmonic bias ½κd² whose periodic displacement d folds. Both became one registered operator, `cv_torsion_bias`, with four distinct atoms, a function choice among none / cos / sin, and multiplicity, reference, amplitude, force constant, and coupling all bindable to global parameters; it batches, belongs to a new cost family with its own microbenchmark, and declares a shared term so that a torsion and its cos and sin are recognized as one dihedral — on the real configuration, twenty torsion requests resolve to eight unique and eighty atom-point requests to eighteen [experiments/2026-11-23_md2_torsion §0]. The reference oracle is deliberately independent of the kernel: energy analytic, forces by the complex-step derivative, which carries no subtraction error; checked against the analytic form on 300 random configurations × three functions to 4.4e-16 in angle and 6.1e-14 in relative force. That oracle replaced a first draft whose central finite differences failed at 3e-4 on near-collinear geometries — a criterion without justification, corrected before it hid anything.

The spill gate fired for real. The first kernel called double-precision `cos` and `sin`, and `cudaFuncGetAttributes` reported a 40-byte stack frame; the cost model declared the lowering infeasible and its calibration test failed — exactly the path that had previously been reachable only with synthetic constants. An isolated probe (`cuobjdump --dump-resource-usage` on small kernels) showed `cos` and `sin` each carrying a 40-byte stack while `atan2` and `floor` carry none, and the fix was algebraic rather than a compiler hint: cos(nφ) and sin(nφ) are formed by repeated multiplication from cos φ = X/R and sin φ = Y/R, and the amplitude and reference collapse into two host-computed constants, A = c·cos(n·x0) and B = c·sin(n·x0), since c·cos(nφ − n·x0) ≡ A·cos nφ + B·sin nφ. The kernel no longer calls a trigonometric function; stack and local usage are zero; the identity is exact. The operator raised the ABI to 12, additively, and the suite to 352 passed; of the 78 baseline plan dumps, all are unchanged apart from the ABI field and the derived-set listing that now includes the new operator [same, §1].

Lowering does not yet exploit the shared term: within the batch kernel each operator still computes its own φ, twenty times where eight would do. The shared-term report is the input to that future work, and the measured numbers below are obtained without it.

## 4 Verification methodology

Every transformation this infrastructure applies is gated against what it transforms; the table is the summary and the gates are the claims.

| Transformation or gate | Compared against | Worst deviation | Evidence |
|---|---|---|---|
| template instantiation | unfused execution | energies/records bitwise; forces 3.3e-16 | v1_1 |
| fusion (fixed plan) | unfused execution | 2.7e-15 (records, per-operator energy) | v1_3 |
| fusion (cost-model plan) | unfused execution | 2.7e-15 records / 3.1e-16 state | v1_6 |
| CUDA graph (both paths) | ordinary launch | bitwise (unfused); 1.3e-16 (fused 32 CV) | v1_4 |
| memory plan | per-slot allocation | bitwise (records); 5.3e-17 (state) | v1_5 |
| host seam, fused & unfused | OpenMM-native double context | rounding-bound gate 10/10 on two GPUs; dE ≤ 1.4% of bound | 2026-11-20_md_force_region |
| host seam semantics | setParameter / checkpoint | effect at next evaluation; unchanged after reload | same |
| multi-module Force | separate Forces | energy 0, forces 0 of 70,674 components (mixed & double, 5 configurations) | 2026-11-22_mb_real_multimodule |
| asynchronous execution on/off | synchronous, same Contexts | forces and trajectories bitwise (both GPUs, mixed & double); MOLINK-only energies 0 ulp | 2026-11-24_molink_async |
| torsion operator, fused & unfused | OpenMM-native double context and openmm-ES library | Rounding-bound gate passed. Initial energy difference 8.9e-16 and identical forces against the library | 2026-11-23_md2_torsion |
| torsion oracle | analytic form, 300 random geometries | angle 4.4e-16; force 6.1e-14 relative | same |
| JAX MLP: compacted vs uncompacted | run-to-run noise (2×) | PASS, two configurations, both GPUs | 2026-11-25_jaxmlp_base §4; _fulda §1 |
| JAX MLP vs vendor plugin | NVE total energy | ≈1e-3 kJ/mol (plugin's own noise) | 2026-11-25_jaxmlp_base §6 |
| admission oracle (external plugin) | black-box translation / repetition | translation 3.8e-15 (gate 1e-10); repetition bitwise | 2026-11-18_h1 |
| admission behavior | with/without check; after retire | 21 columns bitwise; exit 2, HI-PLG-008 | same |
| static verifier | injected-defect matrix | 11/11 detected | batch5 |
| CPU oracle / cross-engine | CPU oracle / OpenMM 8.6.1 Reference | 2.7e-15 / 4.3e-15 | batch3 / batch5 |
| runtime regressions | crash replay / backpressure / restart | each sample exactly once; peak ≤ 8; restart streams verbatim | tests/runtime |

Tolerance policies are versioned with their calibration history, and the plan layer is byte-reproducible under fixed constants — the 78-plan baseline diff of §3.3 is that claim's evidence. Long-trajectory final-state deviations (up to 4.5e-11 on K-series controls) are reported as chaotic divergence, with bitwise or tolerance-level identity carried by the gate tests rather than the trajectories [v1_7]. One determinism footnote recurs enough to belong here: the compiler's forces accumulate with double-precision atomicAdd, so repeated runs of one plan differ at the 1e-16 relative level and are gated by calibrated tolerances rather than bitwise equality; and OpenMM's CUDA platform leaves DeterministicForces off by default, so any A/B comparison of trajectories must enable it explicitly — the first admission A/B failed for exactly this reason and passed once enabled, a discriminating check we did not anticipate. The JAX route needs a third kind of gate: the same executable in a different Context differs in its last bits, and the same MLIR compiled twice is not byte-identical, so neither bitwise identity nor a stored reference applies; its gate is agreement within twice the run-to-run noise, estimated from several Contexts — and an early version of that gate failed a correct result because noise from three samples was too small, a reminder that a noise gate is only as good as its sample [experiments/2026-11-25_jaxmlp_base §1].

## 5 Evaluation

### 5.1 JAX force integration and DPA4 performance

We use the pair potential MLP to test reuse of the exporter and runtime (§2.5) and DPA4 to measure the cost of a more demanding force. The matched DPA4 comparison uses a 306-atom water system, mixed precision, a 0.5 fs Verlet step, and 20 warm-up steps. Each arm was timed over three rounds of 100 steps. The three arms were interleaved in two passes on the RTX 5090 [experiments/2026-11-25_jaxmlp_fulda/RESULTS.md §0–§2].

| Force implementation | RTX 5090, pass 1 (ms/step) | RTX 5090, pass 2 (ms/step) |
|---|---:|---:|
| JAX, full pair capacity | 14.341 | 14.342 |
| JAX, compacted pair capacity | 5.122 | 5.121 |
| DeepmdForce | 5.048 | 5.051 |

Compaction reduces the fixed array capacity from 46,665 to 15,837 slots. A deliberately undersized capacity stops on overflow at the second evaluation in the RTX 2080 Ti test. On both GPUs, the differences in energy and force between the compacted and full exports met the test criterion of twice the measured run-to-run variation. In a separate 400-step comparison, the JAX and DeepmdForce total energies agreed to approximately 10⁻³ kJ/mol at the reported checkpoints. The compacted JAX path took 25.47 ms per step on an RTX 2080 Ti, down from 70.62 ms. The available DeepmdForce result on that GPU model was 14.3 ms per step from a separate run, so the cross-implementation comparison there is indicative [experiments/2026-11-25_jaxmlp_base/RESULTS.md §4 and §6 and experiments/2026-11-25_jaxmlp_fulda/RESULTS.md §1].

On the RTX 5090, the compacted route was about 1.4% slower than DeepmdForce in the matched timing runs. In a separate 50-step profile, XLA issued one CUDA Graph launch per force evaluation and the capture contained 485 GPU kernels per evaluation, with almost continuous GPU activity. DeepmdForce used about 750 individual launches per evaluation and the GPU was idle for about 13% of the capture. The reported kernel times per evaluation were 5.07 and 4.62 ms, respectively. GEMM and scatter fusions dominated the JAX kernel time. DeepmdForce spent 1.19 ms constructing its own edge table. The JAX route reused OpenMM's neighbor list [experiments/2026-11-25_jaxmlp_fulda/RESULTS.md §3].

### 5.2 Setup

The standalone study uses grid systems (0.4 nm spacing, periodic), bonds plus cutoff LJ (1.0 nm) and velocity Verlet, with K = 0/2/8/32 GPU-local CVs at N = 1000/4096 and two skew controls (S256: one 256×256 contact plus fifteen 8×8; L256: one large contact only), on RTX 2080 Ti (sm_75) and RTX 5090 (sm_120), 200 warm-up and 2,000 timed steps × 3 repeats with B1–B5 interleaved and order rotated per repeat after a monotone ~3% drift appeared in sequential runs; GPU clocks, temperature, and power are sampled before each run [v1_7]. Host-seam experiments use DHFR with PME and LangevinMiddle at 2 fs, ten rounds × 2,000 steps, order shuffled per round, paired against base, with 95% bootstrap intervals [2026-11-22_md2_foundation §5]. Every fusion choice reported is the cost model's own output.

### 5.3 Ablation B1–B5 (standalone executor)

p50 ms, median of 3 repeats [v1_7_ablation/summary_*.md]:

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

Graph replay is 1.00–1.05× everywhere and adds at most 2% on top of fusion; fusion is the entire effect — 2.07×/2.75× at K32 N=1000 with kernels per step falling from 91 to 12 — decaying to 1.11×/1.21× at N=4096 as the physical kernel's share grows. The memory planner cuts allocation bytes 18–28% and measured device memory 47% at N=110,592; it is speed-neutral on 2080 Ti but regresses S256/L256 by 2–6% on RTX 5090, consistently across repeats and unexplained (hypothesis: arena layout sharing cache lines with atomically accumulated buffers; no discriminating experiment run) — reported as-is.

### 5.4 Negative examples and cost-model accuracy

The required negative example exists and is not contrived: fusing a large skew contact into a single block serializes parallelizable work and measures 18×/35× slower than unfused on 2080 Ti (S256/S512) and 21×/56× on 5090; the cost model rejects it on both architectures and keeps the three-stage batch boundary. On L256, carrying one large CV only, it refuses to fuse at all — its single-block plan predicted 8 ms against 245 µs unfused — so the system's default answer to "should this fuse?" is sometimes simply no [v1_6, v1_7]. Across 12 workload×machine groups the model's plans come within 0.3% of the measured fastest, and four CV compositions yield four distinct plans, enforced by unit test. This version adds the same negative at the host boundary, in the opposite direction: with 2 CVs, entering the compiled region at all costs more than the host's own path (module-fixed overhead of roughly 10 µs — gather/scatter 4.4, two precision conversions, zeroing, reduction — dominating two cheap CVs), the selector picks the native path, and measurement confirms it was right [2026-11-20_md_force_region §3; 2026-11-22_md2_foundation §5]. Whether to fuse and whether to enter are the same kind of decision, and both directions now have measured refusals.

### 5.5 One-time costs and amortization

K32 N=1000 compilation costs about 0.28 s on 2080 Ti and 0.10 s on 5090 (beam search dominating), against per-step savings of 0.343 / 0.229 ms — break-even at ≈810 / 445 steps, with the first step already at steady-state latency; calibration is per-machine, once, in seconds [v1_7]. The host seam adds its own one-time costs — plan export 0.14–0.66 s, context construction 0.10–0.55 s, first force evaluation about 1 ms — and the self-benchmarking selection of §3.3 costs 3.8–6.1 s when triggered [2026-11-20_md_force_region §3; 2026-11-22_md2_foundation §6].

### 5.6 Generality cases

Four external consumers now span the contract's axes. The collaborating enhanced-sampling project is the production force leg: sixteen-plus CV families on the common runtime, 1.90×/2.54× loop throughput against thread-tuned openmm-plumed, plumed-driver parity as cited — and since its R5 refactor its runners subclass our runtime modules, making it the runtime's production consumer as well (reported by the collaborating project). The JAX-based MM-PBSA analysis is the observer leg and the admission first case, from integration (twenty columns bitwise, overhead indistinguishable from its own reporter) through admission to retirement, as §2.1 recounts. DPA4 uses both the native-plugin adapter and the JAX force interface. The second JAX model tests reuse of the exporter and runtime (§2.5 and §5.1). The multi-module Force composes two of these worlds — the compiler's plan module and the production CV/bias library — on one host Force with bitwise identity (§2.4). The untested corners are stated: multi-module on single precision, on 5090, and under timing; the JAX route for small per-step operators; MPS shares for sidecars; asynchronous execution on systems other than DHFR and the collaborating project's PTP1B layers.

### 5.7 What we could not measure

DRAM bytes: the profiler returns ERR_NVGPUCTRPERM on both machines and we do not substitute model estimates. Compiler timing in OpenMM covers force-region overhead and backend selection. A matched full sampling run with and without compilation remains open (TODO[2c]). Sidecar resource arbitration under MPS: prepared, not run; the ~4% expectation is inference from the module's own data. The multi-module Force: single precision, 5090, and performance untested; table deduplication and table updates verified only on the probe module. The host seam's engineering edges: orthorhombic boxes only, and the compiler's device-side error flags are not yet read inside the module. Prediction bias: standalone timings run 8–12% below the model, while unfused plans inside an OpenMM context run 18–22% above it (possibly small-kernel launch overlap with the host's own kernels — interpretation, unexamined), and one K=2 timing scattered across 22.9–33.7 µs over five rounds for reasons unexamined; selection is unaffected because its close calls resolve by measurement, and the biases are reported. CSE still reaches reporting, not lowering — the torsion batch computes twenty dihedrals where eight would suffice (§3.4), so §5.9's numbers are what the compiler achieves before exploiting its own shared-term report. The torsion operator is validated on one production layer only: the configurations built on RMSD, contacts, cvpath and path-MSD, and hydration have no operators yet, small systems such as alanine dipeptide were not run, and the torsion CVs cannot be lifted out of the composite job where they also feed a path collective inside the library's own graph (§7). Two repeats of the unchanged fused plan measured 8.2 and 9.3 µs/step on the same GPU; the difference was not investigated. On the JAX base, the compacted route's remaining 1.8× gap to the vendor's plugin on 2080 Ti is unprofiled, and the route is not bitwise reproducible on the GPU for reasons not traced. Admission's three operational gaps and the missing force class are restated in §7. Registers and spill are instrumented for template kernels only; sm_86/89 binaries were built but never run for lack of machines; NVRTC remains unimplemented and template instantiation sufficed for all V1 workloads.

### 5.8 In-host compilation and three-way selection

Inside real OpenMM on DHFR, the CV region's per-step overhead (paired with base, order shuffled):

RTX 5090, base 0.1421 ms/step [2026-11-20_md_force_region §3]:

| K | KC unfused | KC fused | OpenMM-native | fused launches/kernels |
|---|---|---|---|---|
| 2 | +10.7 µs (4/7) | +10.1 µs (nothing to fuse) | **+5.3 µs** | — |
| 8 | +55.7 µs (10/22) | **+11.9 µs** | +68.0 µs | 4 / 6 |
| 32 | +254.1 µs (34/82) | **+18.5 µs** | +391.0 µs | 4 / 6 |

RTX 2080 Ti, base 280.0 µs/step; predictions are true predictions (module overhead fitted on the empty plan, not on these rows) [2026-11-22_md2_foundation §5]:

| K | KC unfused pred/meas | KC fused pred/meas | native meas | selector's pick | measured fastest |
|---|---|---|---|---|---|
| 2 | 37.1 / 31.6 | 26.3 / 27.1 | 23.9 | openmm_native | openmm_native ✓ |
| 8 | 113.1 / 92.8 | 27.0 / 31.1 | 122.0 | kernelcraft:fused | fused ✓ |
| 32 | 456.8 / 387.1 | 36.3 / 35.7 | 556.2 | kernelcraft:fused | fused ✓ |

The fused plan's launch count does not grow with K — four launches and six kernels at every size, overhead crawling from 10.1 to 18.5 µs as K goes 2 → 32 — while unfused grows to 34 launches and 82 kernels, and the host's native custom forces grow fastest of all. When calibration or alternative-cost information is missing and the selector benchmarks the candidates itself inside OpenMM, all three K values are again chosen correctly, at 3.8–6.1 s per decision [same experiment §6]. At K=2 the native and fused paths sit within ~12% — the same order as model error — which is precisely the regime the self-benchmarking branch was designed for, and it decided correctly on measurement rather than prediction. "Compile or not" is thereby a tested choice, not a thesis.

### 5.9 Application example from openmm-ES

We used the openmm-ES PTP1B setup to test whether a CV family from an application can be moved into a compiled region. The 48,652-atom configuration uses an 8 nm orthorhombic box and CUDA mixed precision. The openmm-ES configuration resolves twenty C2 variables, including six backbone torsions, two χ angles, and twelve cosine and sine terms, with frozen harmonic biases. The fused plan uses three launches and the unfused plan uses twenty-two. Both pass the host gate of §3.3 against OpenMM-native forces in a double context on both GPUs. At the initial configuration, the fused result differs from the openmm-ES library by 8.9 × 10⁻¹⁶ in energy and agrees exactly in force. Both energy and force agree exactly after 200 Langevin steps on the RTX 2080 Ti [experiments/2026-11-23_md2_torsion/RESULTS.md §2–§2c].

Per-step overhead, paired with base, ten rounds × 2,000 steps, 95% bootstrap intervals:

| Implementation | RTX 5090 (base 208 µs) | RTX 2080 Ti (base 555 µs) |
|---|---|---|
| KERNELCRAFT fused | **+8.2 [8.0, 8.5]** (repeat: +9.3 [9.2, 9.4]) | **+30.1 [29.1, 31.5]** |
| production library, release at test time | +19.1 [18.8, 19.3] (next release: +12.1 [11.9, 12.3]) | +37.4 [36.4, 38.6] |
| KERNELCRAFT unfused | +102.4 [102.1, 102.6] | +133.3 [131.8, 134.8] |
| OpenMM-native (CustomTorsionForce + CustomCVForce) | +439.0 [438.7, 439.3] | +543.4 [542.8, 543.9] |

The four-way comparison inside OpenMM selects the fused plan on both GPUs. With the faster openmm-ES 0.8.16 candidate on the RTX 5090, C2 overhead measured 12.1 µs per step for the library and 9.3 µs for the fused plan. The earlier round used version 0.8.15 and measured 19.1 and 8.2 µs, respectively. The change from 8.2 to 9.3 µs across rounds used the same fused code and plan. This comparison measures the C2 force region with frozen biases [experiments/2026-11-23_md2_torsion/RESULTS.md §2b–§2c].

In a separate full-job test, openmm-ES measured the effect of enabling asynchronous MOLINKForce execution. For its 55,000-step PTP1B C3 + OPES job, loop throughput increased from 3,802 to 4,116 steps/s (+8.3%). The recorded Job.run() times were 17.54–17.69 s for the two post-startup synchronous runs and 16.41–16.44 s for the three asynchronous runs. A separate three-Force composite job improved from 3,255 to 3,666 steps/s (+12.6%). These are comparisons of synchronous and asynchronous execution using the application's CV/bias implementation [openmm-ES: experiments/2026-11-25_ptp1b_job_async/RESULTS.md].

In openmm-ES measurements at the single-CV scale on DHFR (RTX 5090), the contract path adds 0.004–0.077 ms/step across the library's CV families, against 0.14–0.19 for a thread-tuned openmm-plumed and about 0.26 for TorchScript; optimal-RMSD runs at +0.040/+0.077 ms/step where PLUMED needs +0.149–0.177, and path-MSD undercuts PLUMED's best thread setting by 2.6–3.8× [collaborating project: experiments/2026-11-08_molink_rmsd, 2026-11-11_molink_pathmsd, 2026-11-14_molink_group_timing]. The neighbor-list service closes the loop with a real consumer: hydration over 7,023 waters and 256 solute heavy atoms costs +0.0581 ms/step through the shared table versus +0.1419 computing all pairs (2.44×), and 1.42× on the whole step [collaborating project: experiments/2026-11-11_molink_neighbor_hydration]. At the campaign scale, well-tempered metadynamics on the 2D φ/ψ CV sustains 1098 ns/day against 579 for openmm-plumed with eight threads (1.90× loop throughput, sidecar and background checkpointing included on our side), and 1041 against 410 on the ~10⁵-pair coordination CV with PLUMED at sixteen threads (2.54×); PLUMED's switch is lengthened in their configuration, a definitional difference we note rather than hide [collaborating project: experiments/2026-11-05_metad_profile, 2026-11-07_metad_coordination].

The openmm-ES comparisons also identified two numerical questions. Steinhardt internal Q agreed with PLUMED to approximately 10⁻¹², compared with 10⁻¹⁴ for the TorchForce path, and the associated energies lay two to four times above the double-precision floor. Two whole-protein group definitions disagreed and were excluded from matched comparisons [openmm-ES: experiments/2026-11-15_molink_plumed_more].

## 6 Related work

The measurements distinguish three costs. In the standalone KERNELCRAFT workloads, Graph replay alone yields at most 1.05×, while fusing small CV operators produces the larger step-time reduction (§5.3). Inside OpenMM, the relative cost also depends on the module's fixed overhead, which favors the native path at two CVs (§5.8). Asynchronous execution addresses another cost by overlapping the module chain with the host force computation (§2.4).

An independently compiled JAX force can use CUDA Graph replay within its own runtime. In DPA4, compaction reduced the work presented to the fixed-shape executable and closed most of the gap to DeepmdForce on the RTX 5090. The RTX 2080 Ti result leaves hardware-dependent differences open (§5.1). A lagged observer has a different execution cadence. The MM-PBSA analysis takes about 85 ms per frame and runs every 5,000–25,000 MD steps, with a handoff of approximately 44 KB and an MD step time of about 120 µs. Its natural comparison is the application's asynchronous reporter (§2.4).

Engine extension points bracket the integration-cost story. CustomCPPForce-style C++ forces and TorchScript plugins provide places to compute, each with its own glue and overhead — our TorchScript comparison points (464 µs/step on 2080 Ti, +0.26 ms/step multi-group on 5090) make the cost concrete; openmm-plumed, the practical incumbent for enhanced sampling, is the thread-tuned baseline the contract path is measured against (1.90×–2.54× loop throughput), with its definitional differences noted. MDI standardizes driver–engine interaction at a different granularity; the contract's kind/timing/placement/framework axes are the finer-grained answer to the same integration question. The collaborating project's own manuscript covers the CV/bias library and the application layer; this paper's claims rest on the admission layer, the contract and runtime substrate, composition compilation, and the verification methodology, with the application-level numbers cited to their source. The shared JAX exporter and JaxForce are evaluated as MOLINK components in §2.5 and §5.1.

## 7 Limitations and outlook

The compiler evaluation covers standalone synthetic workloads and force regions measured in OpenMM. The compiled region excludes PME, constraints, and neighbor rebuilds. The host implementation supports orthorhombic boxes, and common-subexpression analysis currently reports sharing opportunities for later lowering. Force-region timings leave the end-to-end effect of compilation in a sampling workflow open. The openmm-ES composite example illustrates an interface constraint. Some torsions feed a path CV inside the application's evaluation graph, so moving them to another module would also require moving their dependent path calculation or exposing the intermediate CV values.

The JAX force results cover two models and a matched DPA4 performance comparison on one GPU generation. The remaining RTX 2080 Ti gap is unprofiled, and the tested GPU force path has run-to-run numerical variation. HamiltonianIR's end-to-end admission case covers an observable. Force admission still requires declarations for force-provider semantics, including numerical tolerances and, where relevant, energy references and coupling to other terms. Sidecar resource arbitration under MPS, validation across more GPU architectures, and the unexplained 2–6% memory-planner regression remain open (§5.7).


---

## 工作台账(投稿前删除;不属于正文)

### 图表清单

| 编号 | 内容 | 状态 |
|---|---|---|
| Fig.1 | 三层架构(准入 / 底座+runtime / 编译器)+ host seam | 画 |
| Fig.2 | 项目 × 合同轴矩阵(JAXPBSA 行含准入 ✓;openmm-ES 行含 R5 runtime ✓;DPA4 行 force ✓) | 画 |
| Fig.3 | K32 一步 IR 前后(91→12)+ RMSD 保留边 | 画(plan dumps 已有) |
| Fig.4 | K0→K32 曲线,B1–B5,双卡 | 数据齐(v1_7) |
| Fig.5 | 分解条形图:graph/fusion/planner | 数据齐(v1_7) |
| Fig.6 | speedup vs N 边界(2.10×→1.11×) | 数据齐(v1_7) |
| Fig.7 | 负例:单 block 预测 vs 实测 | 数据齐(v1_6) |
| Fig.8 | 摊销曲线(810/445 步) | 数据齐(v1_7) |
| Fig.9 | 准入闭环时间线(admit → run A/B 逐位 → retire → 拒) | 数据齐(2026-11-18_h1) |
| Fig.10 | 宿主内三方选择:K=2/8/32 × 三后端,双卡 + 选择标记 | 数据齐(§5.8) |
| Tab.1 | JAX DPA4 对照：全容量、边压实、DeepmdForce，同协议双轮（§5.1） | 数据齐(jaxmlp_fulda §2) |
| Tab.2 | 验证 gate 汇总(§4) | 齐 |
| Tab.3 | 消融主表(§5.3) | 齐 |
| Tab.4 | V1 验收对照(6/7) | 齐 |
| Tab.5 | observer A3 对照 | 齐 |
| Tab.6 | 多模块开销解剖(+18 µs/Force、+16 µs/表;去重收益) | 数据齐(mb_step0/mb_impl) |
| Tab.7 | MOLINK 异步 on/off 对拍与 DHFR 每步节省，PTP1B 作业作 openmm-ES 应用示例 | 数据齐(molink_async §1、§1e 和 openmm-ES 原始记录) |
| Tab.8 | openmm-ES 应用示例：PTP1B C2 20 个二面角 CV 的四方对比 | 数据齐(md2_torsion §2、§2b、§2c) |
| Fig.11(新) | 异步时间线:sync 对 async(主流 nonbonded / 侧流模块链 / join) | 画(openmm-ES 的 nsys 时间线在对方仓) |
| Fig.12(新) | JAX 对 DeepmdForce:nsys 拆分(GPU kernel 时间 / 发射方式 / 空闲比例) | 数据齐(jaxmlp_fulda §3) |

### 证据台账(v4 新增行在前;v3 及更早的行原样有效,路径同前)

| Claim | 证据 | 状态 |
|---|---|---|
| 二面角 20 CV(PTP1B,48,652 原子):5090 融合 +8.2 / 重复 +9.3,ost 0.8.15 +19.1、0.8.16 候选 +12.1,不融合 +102.4,原生 +439.0;2080 Ti +30.1 / +37.4 / +133.3 / +543.4 | experiments/2026-11-23_md2_torsion/RESULTS.md §2、§2b、§2c | M |
| 融合计划与 ost_geom_bias 直接比:\|dE\| 8.9e-16、力完全相同;对 OpenMM 原生 double 判据双卡全 PASS | 同上 §2、§2b、§2c | M |
| spill 门真触发:cos/sin 双精度 STACK 40 → cost model 判不可行;恒等式改写后 STACK 0 | 同上 §0(施工中改过的两处,1) | M |
| oracle 改复数步长:300 构型 × 3 func,角 ≤4.4e-16、力相对 ≤6.1e-14;FD 初版近共线 3e-4 失败 | 同上 §0(2)、`oracle_check.py` | M |
| ABI 12;测试 342 → 352;78 基线计划除 ABI 字段与派生集合外不变;共享项二面角 20/8、原子点 80/18 | 同上 §0、§1、§2 | M |
| 异步开/关:力、轨迹(含读 checkpoint)双卡 mixed/double 逐位相同;MOLINK-only 能量 0 ulp;180 一次判据偏紧 FAIL 后改判据 | experiments/2026-11-24_molink_async/RESULTS.md §1 | M |
| 异步计时:5090 mixed 520.0 → 488.6(省 31.4,6.0%);2080 Ti 省 17.0;double 省 294–334 | 同上 §1 | M |
| 高优先级 + 去清零:2080 Ti 省 74.6 → 87.8;5090 上优先级无效(对方解释:nonbonded 占满 170 个 SM、不抢占) | 同上 §1c、§1d(5090 部分为对方报告) | M / 对方报告 |
| 完整作业:PTP1B C3 + OPES 3802 → 4116 步/s(+8.3%);复合作业 3255 → 3666(+12.6%);多 2 个 Force 约 22 µs/步的 nsys 拆分 | openmm-ES `experiments/2026-11-25_ptp1b_job_async/RESULTS.md` | 对方报告(openmm-ES 原始记录已查阅) |
| 异步施工中修的两处:能量缓冲大小;gather 改主流(读 checkpoint 后坐标差末位,谐和约束模块同样复现) | 同上 §2、`probe_diverge*.log`、`probe_energy*.py` | M |
| JAX 底座:通用导出 + 模块;第二个模型工具与模块逐字不变;DPA4 新旧 MLIR 逐字相同、CPU 参照逐位相同 | experiments/2026-11-25_jaxmlp_base/RESULTS.md §0–§3 | M |
| 压实:C 46665 → C2 15837;2080 Ti 70.62 → 25.47 ms/步;溢出负对照第 2 次评估报错 | 同上 §4 | M |
| 5090 计时:JAX 不压实 14.34、压实 5.12、DeepmdForce 5.05 ms/步(两遍,漂移 ≤0.01) | experiments/2026-11-25_jaxmlp_fulda/RESULTS.md §2 | M |
| nsys:JAX 每次评估 1 个 CUDA graph、485 kernel、GPU 占 256.2/260.7 ms;DeepmdForce 约 750 次发射、747 kernel、空等约 13%;kernel 时间 5.07 对 4.62 ms | 同上 §3 | M |
| HLO:约 335 个 fusion + 160 个 cuBLASLt matmul ≈ 500 次发射/评估;时间分布没拆(180 无 nsys) | 2026-11-25_jaxmlp_base §5 | M |
| JaxForce + molink run;与 DeepmdForce 的 NVE 总能量差约 1e-3 kJ/mol | 同上 §6 | M |
| OpenMM 8.6.1 插件;shim 加 `cuCtxCreate_v4` 后 8.73 → 1.22 ms/步 | 同上 §7、§8 | M |
| JAX 路 GPU 不逐位可复现;噪声判据 3 样本偏小致一次误判 | 同上 §1 | M |
| **更正 v3 §6**:大 MLP "不宜重编译" 的原因写错(是边容量浪费,不是融合) | jaxmlp_fulda §2、§3 | 已在 v4 §6 更正 |
| 二面角挪不进 P2(cvpath 输入;M-B 不许模块互读 CV);CVPATH 计划收益上限 1–2%(推断) | docs/PLAN_2026-11-25_KC_CVPATH.md;HANDOFF_2026-11-25 §3.0(对方读代码所得,未核实) | D |
| 2080 Ti 上压实版仍慢约 1.8 倍,未拆 | HANDOFF_2026-11-25 未确认 | 未解释 |
| 宿主内融合:32 CV +18.5 µs vs 原生 +391.0 / 不融合 +254.1(5090);发射恒 4/6 | experiments/2026-11-20_md_force_region/RESULTS.md §3 | M |
| K=2 负例:原生 +5.3 < 融合 +10.1 µs;固定开销解剖 | 同上 §3 | M |
| 宿主判据:一阶舍入上界 10/10 双卡;判据两次失败的方法学记录 | 同上 §2、§2.1 | M |
| 三方选择与实测最快全一致(K=2/8/32,长计时 + 自跑分支) | experiments/2026-11-22_md2_foundation/RESULTS.md §5、§6 | M |
| FL-5 黑盒、CSE(pair 72/65)、自跑 benchmark、按机器逐字段标定缓存;78 计划逐字节不变;300→342 passed | 同上 §0–§2 | M |
| 预测偏差:standalone 偏低 8–12%、Context 内不融合偏高 18–22%(未解释) | 同上 §1(D4)、§5 | M(如实报) |
| 准入闭环:admitted 14.9–19 s、平移 3.8e-15、A/B 21 列逐位、retire 后退出 2(HI-PLG-008) | experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md | M |
| 平移担忧被实测否定(recenter_com;能量逐位 0、margin ≤1.4e-14) | 同上 H1-1 | M(更正 v2) |
| DeterministicForces 默认关导致 A/B 首次不一致(判别性检查) | 同上 H1-6 | M |
| HamiltonianIR 282 passed(ADR-006/-007);molink 191 passed | HANDOFF_2026-11-18;INDEX §4 | M |
| runtime R1/R2 提取 + 回归(崩溃重放恰好一次、背压 peak≤8、续跑逐字) | molink/runtime/EXTRACTION.md;tests/runtime | M |
| openmm-ES R5 生产采用 molink.runtime(子类) | 对方报告(HANDOFF_2026-11-20) | 对方报告 |
| DPA4:jax_dpa4 72.2/14.2 vs DeepmdForce 14.3/5.0 ms/步;适配器端到端 + molink run 400 步续跑 | experiments/2026-11-19_dpa4_*、jax_probe_* | M |
| M-B:+18 µs/Force、+16 µs/表;真实双模块 mixed+double 5 情形逐位 | experiments/2026-11-20_mb_step0_kforce、mb_impl、2026-11-22_mb_real_multimodule | M |
| M-A 第 0 步:发射不在关键路径,≤2 µs(<1.5%),判不值得做 | experiments/2026-11-20_ma_launch_share | M |
| q6 CSR 745→~200、墙钟 1082→535;readout 225→18 ms;PTP1B C5 386→282 | 对方报告(INDEX §6.2 2026-11-22 对表) | 对方报告 |
| 编译区域对完整采样作业的贡献 | 未做匹配比较 | TODO[2c] |
| force_provider 准入类别(MLP:阈值/多输出/零点/耦合) | 未做 | TODO[H2] |
| A3-MPS;DRAM bytes;JAX 小 CV 臂 / HLO 计数;M-B single/5090/性能 | 未做 | 待办 |

### 收尾顺序(v4)

1. 整理两条主评估的复现材料。KERNELCRAFT 保留 DHFR 宿主内对拍、三方选择和 standalone 消融。JAX 保留模型导出、运行入口、DPA4 三臂计时、正确性和 profiler 数据。
2. H2 保留为力模块准入的后续验证。pair_mlp 与 DPA4 可作为案例，当前两者已覆盖接入和运行。
3. PTP1B 作为 openmm-ES 的应用引用。C2 冻结偏置、完整作业异步比较和 P2 的 cvpath 依赖分别落在 §5.9 和 §7。TODO[2c] 保留为独立的融合全作业问题。
4. 保留后续实验清单。JAX 小算子、RTX 2080 Ti 性能归因、CSE lowering、其他 CV、A3-MPS、DRAM bytes，以及 M-B 的额外精度与平台覆盖按各自问题推进。

### 填空顺序(v3,存档;以上面 v4 为准)

1. **2c**:旗舰行 4 端到端——真 MetaD + 融合 CV 区域整跑一程,报 ns/day(与行 3 同口径);顺带把 coordination/contact 接进注册表。
2. **H2**:force_provider 准入类别;DPA4 当第二例。
3. CSE lowering(等 PTP1B CV 清单,与第一个具体算子一起)。
4. A3-MPS(等 fulda 空闲)。
5. DRAM bytes(管理员权限);JAX 小 CV 臂 / HLO 计数(用户定)。
6. M-B 的 5090 / 性能;host seam 三斜盒、设备错误标志上报。
7. 图:Fig.1(seam)、Fig.9(准入时间线)、Fig.10(三方选择)新增,Fig.2 重画;Fig.4–8 数据齐。
