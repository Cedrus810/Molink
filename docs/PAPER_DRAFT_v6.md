# 论文草稿 v6(2026-12-24;由 v5(2026-12-06)改写,v5 保留作记录)

> **v5 → v6 改了什么**
> ① **贡献重排为三条**(2026-12-24 复核意见提出):可重链接的模块运行时;跨模块 GPU 计算优化;统一的 Hamiltonian 计算底座。摘要、§1、§7 按此改写。
> ② **新增正文**:§2.6 共享 GPU 数据与依赖调度,§2.7 声明式组合,§2.8 Hamiltonian 归约层,§2.9 区域模型、换模块、按批求值、多时间步;§3.5 编译器后续;§5.12 完整作业,§5.13 共享边,§5.14 多状态、ML/MM、多时间步。
> ③ **v5 里关掉的开项**:力模块准入(`TODO[H2]`,§2.1);完整作业计时(`TODO[2c]`,§5.12);CSE lowering(§3.4、§3.5);三斜盒与设备错误回传(§3.5);两处续跑缺陷(§2.2);路线 B 的径向 MLP 重复计算(§5.10)。
> ④ **仍然开着**:正文引用文献;torch_cueq 对照臂;组合示例同一 Context 内切换 bias;A3-MPS;DRAM bytes;多时间步的长时间采样;TYK2 自由能的溶液腿没收敛,没有差值;链接原子切断处对照 QM;归约层与 ML/MM 只有 MACE、pair_mlp、DPA4 三种模型。
>
> v2–v5 各版的改动记录在 v5 文件头,不再抄过来。

> **写法约定**:Title–§7 为论文正文代稿,英文连贯行文;方括号引用(`[experiments/…]`、`[docs/…]`)是内部证据(每个数字带出处),投稿时换成正式引用。标注 "reported by the collaborating project" 的数字是对方项目实测,本文引用不占有。推断一律标 "(interpretation)"。"---" 之后是工作台账,不属于正文。
>
> **项目分工**:openmm-ES 的稿件负责 CV/bias 模块库、增强采样工作流和 PTP1B 应用。本文引用这些应用结果。

---

## Title (candidates)

v6 候选(最终选哪个【待补充】):
1. Relinkable Modules, Shared GPU Work, and One Hamiltonian Layer: a Runtime for Composable Molecular Simulation
2. One Contract, Three Layers: Admission, Runtime, and Composition for Composable Molecular Simulation
3. Load the Model, Keep the Vendor Kernels: a Contract-Based Runtime for Composable Molecular Simulation

更早的候选见 v5。

## Abstract

MOLINK is a runtime for composing independently implemented forces, learned potentials, biases, and observers in one OpenMM simulation. It makes three contributions. First, modules enter through a shared contract and can be composed, checked, replaced while a job runs, and restored from a checkpoint; where admission is requested, HamiltonianIR tests a module's declared physics against the code that will run. Second, work that several modules repeat is shared on the GPU. For two pair-potential networks on 2,448 atoms, sharing edge vectors and reducing gradients once lowers the step time on an RTX 5090 from 1.315 to 0.677 ms with concurrent execution; for two DPA4 or two MACE-OFF24 models the same change saves 1.5% and 3.2%. The KERNELCRAFT compiler fuses collective-variable forces, reducing the added cost of 32 variables on DHFR from 254.1 to 18.5 µs per step, and in a complete 200 ps biased job on a 48,652-atom protein system the fused region adds 5.4% to the wall time, against 51.1% unfused and 211% with OpenMM-native forces. Third, module energies pass through one reduction layer that supports weights, model ensembles, multi-state energies, and parameter derivatives. A machine-learned region in a 34,078-atom protein–ligand system runs at 0.459 ms per 2 fs step on an RTX 5090. Models are loaded as compiled artifacts and may carry vendor kernels: MACE-OFF24 medium on 306 atoms takes 1.91 ms per step with cuEquivariance kernels, against 6.58 ms in pure JAX and 26.80 ms through openmm-ml with mace-torch.

## 1 Introduction

A molecular simulation may compute a learned potential every step, update a history-dependent bias at segment boundaries, and analyze selected frames in a separate worker. Each of these modules needs an execution interface that specifies when inputs are available, who owns the buffers and state, and how results enter the simulation. The cost of these operations can be significant when the algorithm itself is inexpensive. Adding multiple modules can also introduce repeated coordinate gathers, neighbor-list conversions, and synchronization [docs/PROJECT_POSITIONING_AND_PAPER_NARRATIVE.md §3].

MOLINK provides a common execution interface for these cases. HamiltonianIR checks declared physical semantics and tracks the admission and retirement of plugins. The MOLINK contract describes inputs, placement, and timing, and the runtime provides the OpenMM bindings and job lifecycle. KERNELCRAFT compiles regions with known numerical operations and effects. It compares fused, unfused, and host-native execution and can measure the candidates in OpenMM when cost information is incomplete. Independently compiled JAX models use the same force interface and retain their own compilation pipeline (§2.5). Across these modules, a reduction layer combines energies, forces, and derivatives into the Hamiltonian that the simulation integrates (§2.8).

We evaluate three contributions.

1. **A relinkable runtime for heterogeneous modules.** A module contract covers forces, periodic updates, and observers. Compositions are declared, checked before any Context exists, and recorded in the job's identity. A running job can replace a module, carry a module's internal state through a checkpoint, and refuses to resume when the composition has changed (§2.1–§2.5, §2.7, §2.9, §4).
2. **GPU optimization across module boundaries.** Modules share neighbor tables, edge vectors, and one gradient reduction, and independent modules run on separate streams. A compiler fuses eligible force regions and evaluates repeated geometry once. In both cases the choice is made by a calibrated model or a measurement, and we report where sharing or fusion does not pay (§2.6, §3, §5.3–§5.8, §5.12, §5.13).
3. **One layer for Hamiltonian computations.** Weighted sums, ensemble disagreement, multi-state energies, parameter derivatives, and region models that replace part of a force field are expressed over the same modules (§2.8, §2.9, §5.14).

These rest on a reusable JAX force path in which an exported model can call kernels from an external library without Python or JAX in the host process (§2.5). We compare DPA4 with DeepmdForce on two GPU generations (§5.1) and run MACE-OFF24 medium in three ways (§5.10). A separate section combines a JAX potential and a compiled bias in one Context (§5.11).

The verification section reports a negative finding that constrains every bitwise comparison of trajectories in this paper and, we expect, in others: with stock OpenMM alone, a continued run need not be bitwise identical to the run that never stopped, even in deterministic mode (§4).

The openmm-ES project provides an application example of the same runtime for enhanced sampling (§5.9). Its CV definitions, sampling workflow, and PTP1B application results are attributed to that project.

## 2 The three-layer substrate: admission, contract, execution

The three layers own different IRs with similar names and disjoint jobs. HamiltonianIR's IR is the Hamiltonian itself — terms, units, λ — and it decides whether declared physics can compose. MOLINK's IR is a scheduling graph over tasks, edges, and buffers with read-write legality, and it decides who runs, when, in which process, with which resources. KERNELCRAFT's IR is the step IR (levels L1–L4), and it decides how one step's operators share the GPU. None duplicates another. Conventions are pinned once: physical constants follow measured OpenMM values (two unit charges 1 nm apart measure 138.93545764438198 kJ/mol on both OpenMM 8.5.2 and 8.6.1 Reference platforms) [docs/ADR_2026-11-16 §3], and naming, directory layout, manifest format, and error-code prefixes follow MOLINK.

### 2.1 Physical admission (HamiltonianIR)

The admission layer answers a question the other two do not: physically, can this compose? Its object is the Hamiltonian-level declaration, not the schedule. A plugin states which Hamiltonian terms it replaces or adds, in what units, with what claims; the layer checks self-consistency, double counting, silent omission, and that what runs matches what was declared. Admission proceeds in three stages — declaration, static audit, black-box execution checks — and a check-once policy keyed on five identity classes (physical definition; algorithm implementation — code, weights, dependencies; compilation conditions; validation scope; dynamic inputs, which are only evaluated, never re-admitted) decides when a plugin must be re-checked. The lifecycle runs admit → compose → execute → change-detection → re-verify → replace-or-retire, with declarations, implementation identities, and evidence retained after retirement so past combinations remain interpretable [physics/hamiltonianir/docs/PROJECT_DESIGN.md §3–§8; ADR-006, ADR-007].

The loop has now been exercised end-to-end on a real external module, and the exercise corrected one of our own predictions. We had inferred, from a design document's phrase that "the grid does not move", that a grid-fixed observable such as MM-PBSA could not pass the translation-invariance gate. Measurement said otherwise: the module recenters the solute's center of mass onto the grid every frame, so a rigid translation is subtracted exactly in fp64 before the fp32 solver sees it — after translations up to 1 Å in two directions, all eleven energy and SASA fields are bitwise unchanged and margin fields move at most 1.4e-14 relatively [experiments/2026-11-18_h1_jaxpbsa_admission_probe, H1-1]. The end-to-end run on S4 (2,387-atom solute subset, 2080 Ti) then proceeds: the JAXPBSA declaration (eighteen analysis fields plus a text flag column) is admitted in 14.9–19 s with seven static checks and four oracle checks passing, the oracle's prescribed translation of (0.137, −0.211, 0.061) nm producing a maximum relative change of 3.8e-15 against the 1e-10 gate; the module runs through the observer contract twice — once with the admission block, once without — and the two runs agree bitwise across all twenty-one output columns; after retirement, a third run exits with code 2 and the registry's error HI-PLG-008, writing no results, with history recording admitted → retired [same experiment, H1-3/H1-6]. One methodological finding deserves a sentence: the first A/B comparison disagreed at ~1e-3, and the discriminating check was not in our code at all — OpenMM's CUDA platform leaves DeterministicForces off by default, so the two MD trajectories themselves differed; enabling it made the disagreement vanish, and admission-side comparison now always enables it. Three operational gaps remain and are reported as such: the admission entry and the run entry are not automatically cross-checked against the same declaration; file paths generated at runtime can be misjudged by identity comparison; and manifest edits after admission are not re-compared. These gaps describe the observer path as tested in November.

Force modules now have their own admission category. The oracle builds the same Force that the job will load and tests repeatability, translation, minimum-image invariance, and forces against finite differences of the energy. GPU modules are not bitwise repeatable, so the policy uses calibrated tolerances: each limit was set at least 100 times above the largest value measured for two models, two configurations, and two GPUs, which means that a uniform force error of up to about 4% can pass while a sign error or a missing term cannot. The pair MLP and DPA4 were admitted; `molink run` compares the registered identity before starting and exits when, for example, the runtime library or the total charge has changed [experiments/2026-12-07_h2_force_admission]. The first policy had a blind spot. Tolerances relative to the total energy allowed about 102 kJ/mol for DPA4, whose absolute energy is near −2.05e7 kJ/mol; the current policy adds checks that do not depend on the energy zero and tightens this to about 0.4–1.2 kJ/mol without a new constant [experiments/2026-12-16_admission_loaded]. The registrations on the RTX 5090 machine predate this last policy. The declared energy zero is recorded and not verified.

### 2.2 The module contract, substrate, and runtime (MOLINK)

The contract is declarative. A module ships a manifest stating what it computes and what it requires, along four axes: kind (force / observer), timing (same-step / lagged / segment-boundary), placement (in-process / sidecar), and framework (C ABI / JAX worker). Three classes of information stay separate: capabilities are fixed in the manifest at release time, instance configuration at creation, and per-binding state at each evaluation [docs/CONTRACT_v0.2 §3; docs/PROJECT_POSITIONING §4.2]. A single validator dispatches on version × kind: the v0.1 force path is preserved verbatim, while v0.2 adds the three-kind combination table, including timing and lifecycle validation for segment-boundary periodic updates; the observer combination delegates to its own validator, currently locked to lagged + sidecar [molink/manifest.py; docs/archive/handoffs/HANDOFF_2026-11-18].

Beneath the contract sits a job runtime that methods previously rebuilt for themselves. It was extracted, file by file with sha256 provenance, from the collaborating project's production code: transport and state storage, the segment loop with strict and asynchronous modes, sidecar workers with backpressure, multi-walker coordination, trajectory and statistics handling [molink/runtime/EXTRACTION.md]. Its regression suite is the interesting part: kill-and-restart and rollback protocol tests, bitwise strict-equals-local equivalence, checkpoint-restart reproducing colvar and bias-version streams verbatim, crash replay delivering each sample exactly once, and a backpressure test bounding peak queued rounds at eight with a negative control [tests/runtime]. The unified entry point `molink run` dispatches by declared kind — segment loops for periodic updates (in-process or sidecar), the observer reporter for lagged analyses, and force providers through the adapter of §2.4. The runtime's first production consumer is its own origin: the collaborating project's runners are now subclasses of these modules (reported by the collaborating project). The full molink suite passes 505 tests (2026-12-25). The observer channel remains socketpair-based by deliberate deferral; the replacement seam is preserved.

The host Force gained one execution option that changes no number in this paper except wall clock. By default a MOLINKForce runs its chain — coordinate gather, every module, force scatter — serially, behind the host's own force computation. With `setAsyncExecution` enabled the gather stays on the main stream ahead of the fork, the modules and the scatter run on a non-blocking side stream, and a post-computation hook joins the result back by integer atomic addition into the host's force buffer; a private 64-bit fixed-point force buffer and an energy buffer per Force carry the side stream's output [docs/MOLINK_ASYNC_EXECUTION_DESIGN.md]. Forces are bitwise identical with the option on and off — initial, per-group, after parameter changes, after checkpoint reload — and so are 200-step trajectories and a checkpoint-reload-plus-100-step continuation, on both GPUs in mixed and double precision, on a merged Force carrying the compiler module and the production library plus a second compiler Force; MOLINK-only group energies differ by 0 ulp [experiments/2026-11-24_molink_async §1]. Two defects surfaced only because the gate was bitwise, and both are instructive. The private energy buffer was sized at kernel initialization from a buffer OpenMM had not yet allocated, so it read four bytes; in double precision the upper half was never cleared and the energy accumulated across evaluations (2×, 3×, …). And with the gather on the side stream, trajectories diverged from the synchronous ones only after a checkpoint reload that happened to undo an atom reordering — the first evaluation after the reload handed the modules coordinates differing in the last one or two bits, float-rounding scale — reproduced with a plain harmonic restraint module and therefore not a property of either real module; moving the gather to the main stream before the fork made it disappear. Which host-side step rewrites the gathered data was not traced.

Periodic updates that cross the segment boundary had a transport cost of their own. Tables travelled as JSON lists, and the largest production grid in the collaborating project's use (302 × 763 = 230,426 points) cost 10.00 ms to encode and 3.32 ms to decode on the CPU, which the collaborating project's breakdown placed at about 420 of 570 ms per checkpoint (reported by the collaborating project). The protocol now carries float64 arrays of any shape as binary frames, in the result, ready, and checkpoint messages, and the checkpoint stores them in a companion `tables_<step>.npz` written before the `state.json` that makes the checkpoint valid; arrays nested anywhere in a sidecar's state tree are handled, arrays inside lists are rejected rather than silently mishandled, and checkpoints written before the change read back unchanged. With the binary path the same table encodes in 0.23 ms and decodes in 0.007 ms; the copy of the runtime tested before the merge passed 47 tests, including bitwise round trips through all three messages, pruning, and restart [experiments/2026-11-27_boundary_binary/RESULTS.md §1–§3, §5.1, §6]. On the plugin side, `setTableValuesRange` uploads only the differing span of a table, located by a byte comparison: with a 327,683-double table and a changed prefix of 58,048 entries, write plus one force evaluation fell from 0.531 to 0.282 ms on an RTX 2080 Ti, with energies and forces bitwise identical to a Context built from the completed table, including two Contexts sharing one Force and two modules each holding a table [same, §5.2]. The RTX 5090 was not measured. Two defects found in the resume path have been fixed and are covered by fault-injection tests: rolling back to an older snapshot now validates it before any newer one is removed, and checkpoints are named by step and published by the state file last, so an interruption between the two writes no longer mislabels the continuation [experiments/2026-12-07_resume_fixes]. Every resume input is now checked before a byte of the output directory changes [experiments/2026-12-16_resume_guard]. Two silent failures were closed in the same period: a JAX model that exceeded its edge capacity in the last evaluation of a job could exit with code 0 and write the affected output, and now stops before the commit [experiments/2026-12-08_jax_overflow].

### 2.3 Enhanced-sampling modules in openmm-ES

The openmm-ES project uses the in-process force contract for a CV/bias module library spanning sixteen-plus CV families — distances, angles, torsions, group centers, combinations, coordination and contacts, RMSD variants, radius of gyration, hydration, path MSD, Steinhardt orders — with harmonic, metadynamics, OPES, and eABF biases sharing one runtime [collaborating project: openmm-ES STATUS]. Parity checking was upgraded to direct comparison against the plumed driver: RMSD and path-MSD energies agree to 9.1e-11 and forces to 6.6e-6 once both sides are aligned to the float32 coordinates the modules actually see, and group periodic-boundary chaining agrees across three legs including chains longer than half the box [collaborating project: experiments/2026-11-14_molink_plumed_rmsd, 2026-11-14_molink_group_timing]. The library's internals have continued to improve on their own — a q6 rewrite (CSR ordering, two centers per warp) cut that CV from 745 to about 200 µs/step and the complex workload's median step from 1082 to 535 µs on RTX 5090, a boundary-readout fix cut one read from 225 to 18 ms — numbers we cite as the collaborating project's and rest no claims on [reported by the collaborating project; not independently verified].

### 2.4 Observer and force composition

The observer path now carries its first production tenant end-to-end. A JAX-based online MM-PBSA analysis enters through the lagged-observer contract with zero changes to its own code; per-frame output is bitwise identical to its synchronous path across twenty columns including a flag branch, and across 200,000-step runs (RTX 5090, three repeats, no MPS) its MD overhead is indistinguishable from the module's own asynchronous reporter — 9.95% vs 9.86% at 5,000-step intervals, 1.77% vs 1.44% at 25,000, frame latency about 0.085 s on both sides. A resident worker pool makes the second reporter's construction free (13.7 s → 0.00 s), and a persistent-compilation fix cut first construction from 29–41 s to 11.5 s [experiments/2026-11-15_jaxpbsa_observer_poc RESULTS §6–§7; docs/archive ACCEPTANCE §9; a3_fulda*.jsonl, resident_*.json]. The honest footnote: under MPS the MOLINK path has not been measured; the expectation that it tracks the async reporter's improvement is inference from the module's own 4090 data.

Composition itself has a measured anatomy. Each additional module-bearing Force costs about 18 µs/step and each duplicated neighbor table about 16 µs, both growing linearly — which is the cost the multi-module Force exists to remove: sharing the coordinate gather, force scatter, and neighbor tables across modules on one Force recovers those 16 µs per deduplicated table and about 3 µs per module [experiments/2026-11-20_mb_step0_kforce, mb_impl]. The real-composition smoke test puts the two worlds on one Force: the compiler's plan module and the production CV/bias library (eleven CVs, two neighbor tables) produce energies and forces bitwise identical to running them on separate Forces, in mixed and double precision, across initial, post-dynamics, parameter-change, checkpoint-reload, and continued-dynamics configurations — with both modules' parameter changes taking effect at the next force evaluation [experiments/2026-11-22_mb_real_multimodule].

On DHFR, the estimated savings from capturing only the MOLINK launches were about 2 µs per step, under 1.5% of the measured step time [experiments/2026-11-20_ma_launch_share].

The two execution paths of this paper also share one Context. A job run through `molink run` places a JAX pair potential in force group 1 and a harmonic CV bias of the kind of §5.8 in force group 2, where the bias is supplied in one of three ways — as a KERNELCRAFT fused plan, as the same region unfused, or as OpenMM-native Custom forces — and each arm reports the two groups separately. On the 306-atom water system (RTX 2080 Ti, mixed precision) the JAX group matched its CPU float32 reference within the noise estimated across three Contexts, the bias group matched a double-precision native Context within the §3.3 rounding bound, the sum over groups matched the whole-system energy within the repetition noise, the fused and unfused regions agreed with each other, and tripling a force constant through `setParameter` changed only the bias group, in each of the three bias arms [experiments/2026-11-27_jax_kc_combo/RESULTS.md, A1–A3]. Two of these bounds degenerate to zero at the initial configuration, because the bias is built from that configuration's distances and exerts no force there; the measured differences are at 1e-14, and how the criteria should treat a zero bound is undecided (【待补充】: whether to add a rounding floor to the criteria). Section 5.11 gives the timing. The asynchronous execution option in §2.2 overlaps the module chain with the host's force work. For the DHFR test with the compiled region and CV/bias library on a shared Force, step time fell from 520.0 to 488.6 µs on an RTX 5090 in mixed precision and by 17 µs on an RTX 2080 Ti. In double precision the measured savings were about 300 µs on both GPUs. On the RTX 2080 Ti, the high-priority stream and the removal of a 1.17 MB buffer clear increased the mixed-precision saving to 87.8 µs per step. The openmm-ES tests on RTX 5090 found no effect from changing stream priority [experiments/2026-11-24_molink_async §1 and §1c–§1d]. Application-level timing is reported in §5.9.

### 2.5 Reusable JAX force modules

The JAX interface exports an energy function to StableHLO with static shapes and obtains forces by automatic differentiation. A model can consume positions, box vectors, and global parameters directly, or accept a compacted list of pairs with minimum-image displacements. The runtime loads the compiled PJRT artifact and checks its signature, atom count, periodicity, parameter bindings, and GPU architecture. JaxForce constructs the OpenMM Force from artifact metadata. The same interface runs DPA4 and a pair potential MLP through molink run. Adding the second model required a model adapter and reused the exporter, module, and build script byte for byte [experiments/2026-11-25_jaxmlp_base/RESULTS.md §0–§3 and §6].

The `openmm_force` adapter also runs the existing DeepmdForce plugin through the same job entry point. The native-plugin route was exercised for 400 steps and in a checkpoint continuation [experiments/2026-11-19_dpa4_molink_run/RESULTS.md]. For the JAX route, the OpenMM 8.6.1 build uses the same plugin source as 8.5.2. Extending the primary-context shim to handle `cuCtxCreate_v4` reduced `pair_mlp` step time on 8.6.1 from 8.73 to 1.22 ms in the tested setup [experiments/2026-11-25_jaxmlp_base/RESULTS.md §7–§8]. The DPA4 benchmarks in §5.1 quantify the effect of shape and GPU execution on the cost of this interface.

The exporter can also leave selected operations to a compiled library instead of lowering them itself. JAX lowers some operations to platform custom calls, and the exporter stops on any custom call it does not know. With `--custom-call-lib cueq`, the exporter records the plans that cuEquivariance compiles during lowering, admits `uniform_1d` as the only custom call and still rejects any other, checks that the handles named in the HLO are exactly the recorded set, and writes a second artifact format (`molink.jaxmlp/2`) carrying the plan record, the libraries to preload, and `handle_mode: "stable"`. At load time the C++ module loads the libraries — reusing by name any that the host process has already loaded, so that OpenMM's own NVRTC and cuBLAS are shared rather than duplicated — compiles the plans again on the module's device and in order, and registers the call with the PJRT API once per process. "Stable" means the module requires the replayed handle of every plan to equal the one recorded at export and refuses to load otherwise; no rewriting of the artifact is performed. Three negative controls stop at Context creation with the cause named: a wrong library path, a handle edited from 0 to 7, and `handle_mode` set to a rewrite mode the module does not implement. Two consequences are measured rather than assumed. Two models whose plans differ only in batch size share the deduplicated plans and load together. Two models whose plans differ in structure do not: in one process the second is refused, the first keeps running and a new Context of the first still gives bitwise the same energy. Models exported without the option are unaffected: the pair potential MLP and DPA4 exports are byte-identical before and after the change, and the runtime regression passes [experiments/2026-12-03_cueq_probe/RESULTS.md, sections B2-1, B2-2/B2-5, 补测].

The operator itself was gated before any whole model was tried. On a channelwise tensor product over 306 nodes with 14,526 directed edges, with an FP64 naive implementation as reference and the FP32 naive implementation as the baseline, the energy and output errors of the custom-call route against the reference were equal to the FP32 baseline's and its force error was below it, at two edge capacities; the VJP errors and the equivariance error were within the criteria (twice the larger of baseline and noise, and twice the baseline's, respectively), and finite differences agreed to 1.2e-9. The lowered forward pass contains exactly one `uniform_1d_cuda` call and the VJP contains exactly one as well, with no fallback to the naive path [experiments/2026-12-03_cueq_probe/RESULTS.md, sections B1 and B2-1].

### 2.6 Shared GPU data and dependency scheduling

Two modules that need the same intermediate quantity should not compute it twice. A MOLINKForce can hold named GPU buffers that one module writes and others read. The runtime derives the execution order from these declarations, and nine kinds of invalid declaration, including a missing producer, two producers, and a cycle, are rejected with the buffer and module named. Results computed through a shared buffer were bitwise equal to the same quantity computed inside the consumer, in single, mixed, and double precision [experiments/2026-12-16_module_dataflow]. Modules without a dependency between them can run on separate CUDA streams joined by events. This leaves the results bitwise unchanged on the probe modules; for four independent light modules it shortened the step by 34–39%, a favorable case because each module uses little of the GPU [same, §2b].

For learned potentials the shared quantity is the edge list. A producer module filters the host's neighbor table once and writes edges and edge vectors. Each model differentiates its energy with respect to the edge vectors only, and the producer's reverse pass reduces the gradients of all models to atomic forces in one fixed-point addition. The model code does not change; the export option does [docs/MODULE_DATAFLOW_DESIGN.md §10]. Models with different cutoffs can share the list of the longest one if they declare that they accept a superset, and models acting on different, possibly overlapping regions can share one list over the union of their atoms [docs/MODULE_DATAFLOW_DESIGN.md §12–§13].

Sharing creates a new class of error: buffers with the right shape and the wrong content. In a deliberate miswiring test, six graphs that connected the edges of one producer to the counts or vectors of another, or reduced a gradient zero times or twice, all ran without an error. Three of them returned the correct energy with wrong forces. The buffers now carry a contract with the cutoff, the atom set, the edge set they belong to, and a reduce-once rule, and all six are refused at Context creation [experiments/2026-12-22_edge_provenance].

### 2.7 Composition by declaration

A composition file names the components, their force groups, changes to the host System, and the event schedule. HamiltonianIR applies the same buffer rules as the plugin without touching the GPU, so an incompatible pair is refused before a Context exists; on two valid and five miswired graphs the static check and the plugin agreed. The remaining choices, how much to share and whether to run modules concurrently, are measured on first use and cached per device. On an RTX 5090 the automatic choice matched the best of the six configurations in an exhaustive scan for both a light and a heavy pair of models, at a cost of 3.6 and 13.0 s for the first decision [experiments/2026-12-22_compose].

Changes to the host System are declared too. A patch can mask the bonded terms inside a region, add exclusions, or replace a force, and it either applies completely or leaves the System unchanged; a module that replaces a force must say so in its manifest [experiments/2026-12-22_substrate]. The applied patch, the module configuration, and the schedule form the job's identity, which is compared field by field on resume.

### 2.8 A reduction layer for Hamiltonians

The energy of a composition is a weighted sum of module energies,

$$U(\mathbf x;\lambda)=\sum_m w_m(\lambda)\,E_m(\mathbf x;\lambda),$$

and the runtime applies the same weights to energies, forces, virials, and per-atom energies. A weight may be negative and may be bound to a Context parameter; it may not depend on coordinates. A module can also be marked observe-only, in which case it is evaluated on request and does not act on the dynamics. When several models share a force group, their per-atom force disagreement is computed on the GPU. These features add no measurable cost to an ordinary step (0.331 ms with and without them for two pair models on an RTX 5090), and an observation with readback takes 0.46 ms [experiments/2026-12-22_reduction].

Three uses follow. An ensemble drives the dynamics with the mean force, records the disagreement at chosen steps, and saves configurations above a threshold [experiments/2026-12-22_committee]. A multi-state evaluation returns the energies of many parameter values from one configuration while evaluating each distinct term once. Parameter derivatives combine the derivative of the weight with the derivative that a module supplies itself, and fall back to finite differences for modules that supply none [experiments/2026-12-23_states; experiments/2026-12-23_derivatives_batch]. Review of this layer found that a term with zero weight and an infinite energy could turn unrelated states into NaN, because zero times infinity was summed. Each state now sums only the modules it uses [experiments/2026-12-23_reduction_fixes].

### 2.9 Region models, replacement, batches, and time steps

**Regions.** An exported model can act on a subset of the atoms. Combined with a patch that removes the force field's terms inside the subset, this gives a mechanical-embedding ML/MM potential: the region's interaction with its surroundings stays at the force-field level. Where the region boundary cuts a covalent bond, a link hydrogen is placed along the bond and its force is returned to the two atoms by the chain rule. The link-atom path has been tested on one cut bond, the side-chain methyl of alanine dipeptide in water, against the same model on the five isolated atoms [experiments/2026-12-24_links]. Two regions in the TYK2 complex extend this to whole residues: Ala39, with two cuts, and Val92 together with the ligand, with three cuts because the next residue is a proline. Against the same model on the region atoms plus explicit hydrogens, energies agree within the coordinate rounding bound and forces within 1e-4 of the largest force, and no force-field term remains inside the region. In 5 ps of NVE from one starting point, at 1 and 2 fs, the energy drift shows no consistent ordering relative to the pure force field, and the mean lengths of the cut bonds stay within 0.001 nm of it [experiments/2026-12-24_residue]. The energetics at the cut have not been compared with quantum chemistry.

**Replacement.** `replaceModule` swaps a module inside a live Context. The new module is created, checked against the existing contracts, and evaluated once on the current coordinates; any failure, including a non-finite energy, leaves the old module in place with bitwise unchanged forces. A module may export internal state, which is saved with the checkpoint and can be converted by its successor. A job that replaced a model twice and was interrupted twice matched the uninterrupted job to 5.7e-14 kJ/mol [experiments/2026-12-23_replace_module; experiments/2026-12-23_lifecycle].

**Batches.** The same exported model can evaluate many frames, parameter values, or molecules of different composition at once. This path rebuilds the model in a JAX process and is meant for analysis rather than for the simulation loop [docs/DESIGN_2026-12-23_BATCH.md].

**Multiple time steps.** A learned potential contains bond vibrations, so evaluating it less often than the force field is unstable by itself. We keep the complete force field in the fast group and place the model minus the force field's terms inside the region in the slow group; the total potential is unchanged. The integrator is OpenMM's own and is built after all patches and modules are in place, so no force can be left out of the split. The split, the inner step, and the ratio are part of the job identity [docs/DESIGN_2026-12-23_MTS.md; experiments/2026-12-24_mts_run].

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

The measurements in §5.9 were made before the shared term was exploited: within the batch kernel each operator computes its own φ, twenty times where eight would do. Section 3.5 describes the lowering that followed.

### 3.5 Shared geometry, more operators, and host edge cases

The shared-term report now has a lowering. For torsions, a template evaluates each unique dihedral once and lets its members accumulate dU/dφ before one force application; on the configuration above this reduces twenty evaluations to eight, with energies bitwise equal to the batch template. It is not always faster. On an RTX 2080 Ti it was 25% slower for those twenty members and about 2.4 times faster for 1,536 members over 512 dihedrals [experiments/2026-12-08_kc_torsion_cse]. Sharing is therefore an option of the cost model, and at the four sizes tested the model chose the template that was measured faster [experiments/2026-12-16_kc_cse_auto].

The same idea covers the other variables added since: distances, angles, RMSD, coordination numbers, path variables, center-of-mass distances, and radii of gyration, with harmonic, wall, or updatable spline-table biases. A grouped kernel evaluates each unique variable once for all its consumers. On a test region of 18 operators over 8 unique variables the step fell from 6.14 to 2.80 ms on an RTX 5090 and from 7.98 to 3.68 ms on an RTX 2080 Ti, with bitwise equal energies and forces [experiments/2026-12-16_kc_p2]. Part of the cost was a defect of ours. The Jacobi iteration behind RMSD and path variables stopped only when off-diagonal elements were exactly zero, which rounding usually prevented, so it ran all fifty sweeps. Setting the eliminated element to zero after each rotation ends it in five to seven sweeps; one RMSD evaluation over 200 atoms fell from 502.5 to 75.9 µs on the RTX 5090, with unchanged results except at configurations where the optimal rotation is not unique [experiments/2026-12-22_jacobi]. The 6.14 and 2.80 ms above were measured before this fix and have not been repeated.

Two limits of the host seam are gone. Triclinic boxes are supported in OpenMM's reduced form, with orthorhombic results bitwise unchanged. Device-side errors now reach the host before an output or checkpoint is written; previously an out-of-range atom index silently dropped a term worth 4.148 kJ/mol. The check costs about 1% per step in a 64-atom worst case [experiments/2026-12-09_kc_host_boundary].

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
| periodic-update tables: binary frames | JSON list path; old-format checkpoints | bitwise round trip through three messages, pruning, restart; old checkpoints unchanged; 47 passed | 2026-11-27_boundary_binary |
| partial table upload | Context built from the completed table | energies and forces bitwise, including shared Force and two modules | same |
| `uniform_1d` custom call | naive FP64 reference, FP32 naive as baseline | energy and output equal to baseline; force below it; two capacities | 2026-12-03_cueq_probe B1 |
| cueq loader negative controls | wrong library path / edited handle / unsupported handle mode | refused at Context creation, cause named | same B2-5 |
| JAX potential + compiled bias in one Context | CPU float32 reference; native double Context; fused vs unfused | all criteria met except two with a zero bound (§2.4) | 2026-11-27_jax_kc_combo A2 |
| MACE-OFF24 medium, three implementations | FP64 naive reference (shown layer-wise equal to mace-torch FP64) | cueq: energy ≤ 4.05e-3 kJ/mol, force ≤ 3.45e-2 kJ/mol/nm over 7 frames; pure JAX: 7 frames; openmm-ml arm: forces 7 frames, energy outside the bound on one frame by about 4 FP32 ulp | 2026-12-04_mace_fulda |
| checkpoint continuation | another continuation from the same checkpoint | bitwise for the same history; a continued run need not be bitwise equal to an uninterrupted one (stock OpenMM) | 2026-11-27_resume_divergence |
| force admission (GPU modules) | finite differences, repetition, translation, minimum image | pair MLP and DPA4 admitted on two GPUs; changed library or charge refused | 2026-12-07_h2 |
| shared GPU buffers | same quantity computed inside the consumer | bitwise, three precisions; nine invalid graphs refused | 2026-12-16_module_dataflow |
| shared edge vectors, one gradient reduction | separate evaluation, run-to-run noise (2×) | within bound for three models; six miswired graphs refused | 2026-12-16_shared_edges; 2026-12-22_edge_provenance |
| weighted reduction | weighted sum of raw module forces | ≤ 1.5 units of the 2⁻³² fixed-point grid | 2026-12-22_reduction |
| multi-state energies and derivatives | state-by-state evaluation of the System | ≤ 7e-10 kJ/mol | 2026-12-23_states |
| module replacement | Context built with the new module | bitwise (probe; pair MLP with shared vectors); failed replacement leaves forces bitwise unchanged | 2026-12-23_replace_module |
| virial of learned potentials | CPU reference / finite differences | ≤ 1.0e-6 / ≤ 6.1e-4 relative (RTX 2080 Ti) | 2026-12-22_virial |
| ML/MM energy | force field − region + isolated model | 3.2e-4 kJ/mol (34,078 atoms) | 2026-12-22_tyk2_mlmm |
| overlapping regions, inclusion–exclusion | FP64 direct sum | 5.7e-14 kJ/mol after the fix described below | 2026-12-23_regions_stats |
| multi-time-step split through `molink run` | same split in a script; interrupted run | bitwise on the Reference platform | 2026-12-24_mts_run |

Tolerance policies are versioned with their calibration history, and the plan layer is byte-reproducible under fixed constants — the 78-plan baseline diff of §3.3 is that claim's evidence. Long-trajectory final-state deviations (up to 4.5e-11 on K-series controls) are reported as chaotic divergence, with bitwise or tolerance-level identity carried by the gate tests rather than the trajectories [v1_7]. One determinism footnote recurs enough to belong here: the compiler's forces accumulate with double-precision atomicAdd, so repeated runs of one plan differ at the 1e-16 relative level and are gated by calibrated tolerances rather than bitwise equality; and OpenMM's CUDA platform leaves DeterministicForces off by default, so any A/B comparison of trajectories must enable it explicitly — the first admission A/B failed for exactly this reason and passed once enabled, a discriminating check we did not anticipate. The JAX route needs a third kind of gate: the same executable in a different Context differs in its last bits, and the same MLIR compiled twice is not byte-identical, so neither bitwise identity nor a stored reference applies; its gate is agreement within twice the run-to-run noise, estimated from several Contexts — and an early version of that gate failed a correct result because noise from three samples was too small, a reminder that a noise gate is only as good as its sample [experiments/2026-11-25_jaxmlp_base §1]. The same lesson recurred on the custom-call path, in the same direction: energy noise estimated from three Contexts came out as zero, and a correct result then failed its bound; five Contexts × twenty evaluations on one configuration showed the energy itself takes three FP32 values across runs, a spread of two ulp, and the bound, not the result, was wrong [experiments/2026-12-03_cueq_probe/RESULTS.md, 补测 §3].

A fourth kind of gate is needed for anything that resumes. We compared a Context that has run N1 steps with a Context newly created from the N1-step checkpoint, stepping both in lockstep and comparing positions and velocities bitwise, on a 48,652-atom protein in water (CUDA mixed precision, DeterministicForces on, no MOLINK and no collaborating code attached). Two runs from scratch are bitwise equal for 100 steps, and two Contexts created from the same checkpoint are bitwise equal for 100 steps. But the Context that had run N1 steps and the Context created from its checkpoint differ from the first step after loading: by 2.35e-9 nm after one Verlet step on the RTX 5090 (2.2–2.9e-9 nm on the RTX 2080 Ti), and under LangevinMiddle on the RTX 2080 Ti by 1.7e-5 nm after 100 steps and 0.03 nm after 300 (on the RTX 5090, LangevinMiddle stayed bitwise equal for the 100 steps compared), the last-digit difference being amplified chaotically [experiments/2026-11-27_resume_divergence/RESULTS.md]. Having the first Context load its own checkpoint does not remove the difference. The state responsible was not identified in this stock-OpenMM case. In a later case with two learned potentials under Langevin dynamics on an RTX 2080 Ti, we could trace the divergence: the uninterrupted run reordered its atoms at step 42 after the checkpoint and the continued run at step 139, and from that point the same random numbers went to different atoms. Both trajectories are valid. Why the reordering times differ is not known, and three stock-OpenMM controls did not reproduce it [experiments/2026-12-22_substrate]. The consequence for methodology is plain: a bitwise comparison is meaningful between two continuations of the same history, and not between an uninterrupted run and a continued one. This finding was first observed by the collaborating project in a production run and is reproduced here in stock OpenMM.

Tests on real devices kept finding errors that unit tests had passed. The clearest case came with several regions in one Force. When models on different atom sets each filtered their own edges, the second model read the first model's edge list, because the loader ignored the offset at which its list began. The energy was wrong by 12 of 117.4 kJ/mol. The two sharing modes were correct, so comparing the three modes with an independent double-precision sum exposed the fault, and all earlier results used one atom set and were unaffected [experiments/2026-12-23_regions_stats].

The opposite error, a criterion tighter than the arithmetic, was as frequent. Requiring bitwise equal energies failed on the last bit of a sum whose order the GPU does not fix, and requiring atomic energies to sum to the total within 1.3e-3 kJ/mol failed on a quantity whose single-precision spacing is 7.4e-4. In both cases repeated evaluation of an unchanged setup showed the same scatter [experiments/2026-12-22_regression].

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

Four external consumers now span the contract's axes. The collaborating enhanced-sampling project is the production force leg: sixteen-plus CV families on the common runtime, 1.90×/2.54× loop throughput against thread-tuned openmm-plumed, plumed-driver parity as cited — and since its R5 refactor its runners subclass our runtime modules, making it the runtime's production consumer as well (reported by the collaborating project). The JAX-based MM-PBSA analysis is the observer leg and the admission first case, from integration (twenty columns bitwise, overhead indistinguishable from its own reporter) through admission to retirement, as §2.1 recounts. DPA4 uses both the native-plugin adapter and the JAX force interface. The second JAX model tests reuse of the exporter and runtime (§2.5 and §5.1). The multi-module Force composes two of these worlds — the compiler's plan module and the production CV/bias library — on one host Force with bitwise identity (§2.4). MACE-OFF24 medium is the third model through the JAX interface and the first whose export carries vendor kernels (§5.10), and a JAX potential and a compiled bias run as two force groups of one job (§5.11). Authors of new modules have a template and a checker: the generated module passes unchanged, and six modules with deliberate errors, such as a reversed force on one atom or half the virial, were all caught, one of them only after the template's test systems had been given different parameters [experiments/2026-12-23_sdk]. The untested corners are stated: multi-module on single precision, on 5090, and under timing; the JAX route for small per-step operators; MPS shares for sidecars; asynchronous execution on systems other than DHFR and the collaborating project's PTP1B layers.

### 5.7 What we could not measure

DRAM bytes: the profiler returns ERR_NVGPUCTRPERM on both machines and we do not substitute model estimates. Compiler timing in OpenMM covers force-region overhead and backend selection. A complete biased job is measured in §5.12; its effect on sampling statistics is not. Sidecar resource arbitration under MPS: prepared, not run; the ~4% expectation is inference from the module's own data. The multi-module Force: single precision, 5090, and performance untested; table deduplication and table updates verified only on the probe module. Prediction bias: standalone timings run 8–12% below the model, while unfused plans inside an OpenMM context run 18–22% above it (possibly small-kernel launch overlap with the host's own kernels — interpretation, unexamined), and one K=2 timing scattered across 22.9–33.7 µs over five rounds for reasons unexamined; selection is unaffected because its close calls resolve by measurement, and the biases are reported. §5.9's numbers were obtained without shared geometry (§3.5). The torsion operator is validated on one production layer only; operators for RMSD, coordination, and path variables now exist but no timing against the production library is reported for them, hydration has none, small systems such as alanine dipeptide were not run, and the torsion CVs cannot be lifted out of the composite job where they also feed a path collective inside the library's own graph (§7). Two repeats of the unchanged fused plan measured 8.2 and 9.3 µs/step on the same GPU; the difference was not investigated. On the JAX base, the compacted route's remaining 1.8× gap to the vendor's plugin on 2080 Ti is unprofiled, and the route is not bitwise reproducible on the GPU for reasons not traced. Admission's operational gaps for observers are listed in §2.1. Registers and spill are instrumented for template kernels only; sm_86/89 binaries were built but have not been run; NVRTC remains unimplemented and template instantiation sufficed for all V1 workloads.

On the custom-call path: the arm that uses mace's own cuEquivariance acceleration through openmm-ml was not run, so the two cuEquivariance routes have not been compared with each other; the model ran in FP32 on a 306-atom system of one substance, so the per-edge savings identified in §5.10 are estimates from seven water frames; the multi-GPU case where the host is not on device 0 was not tested, by the user's decision that it cannot be tested here; the loader depends on an undocumented environment variable whose meaning we do not know. On the composition example: the fused plan's overhead could not be resolved at any K on the water system, the cause of the Context-to-Context difference was not investigated, and the timing was done on the RTX 5090 only. The segment-boundary binary path was timed on the CPU of one machine for the protocol and on the RTX 2080 Ti for the partial table upload; the checkpoint writing was not timed on a real state by us, and the full-stack numbers of the collaborating project (about 228 µs per step at each boundary for its largest grid, against about 236 with the earlier patch and about 357 on the release) are theirs and unverified by us. The checkpoint finding of §4 has no identified cause in stock OpenMM.

On the reduction layer and region models: replacement was tested with the pair MLP and MACE, not DPA4; batched evaluation, internal module state, and shared edges across different regions were tested on the RTX 2080 Ti only; a full regression of the newest build was run on the RTX 2080 Ti only. The virial from learned potentials agrees with finite differences to 6.1e-4 or better but has not been used for pressure control. ML/MM has been run for at most 1 ns on one protein–ligand system, and not at constant pressure.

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

### 5.10 A foundation model through the same interface: MACE-OFF24 medium with vendor kernels

The custom-call path of §2.5 was exercised on a whole model. MACE-OFF24 medium is a message-passing foundation model for organic chemistry with two interaction blocks, 128 channels, irreps up to l = 3, eight Bessel radial basis functions, a 6 Å cutoff, and ten chemical elements. We reimplemented its forward pass in JAX with the adapter form of §2.5 and exported it twice: once with both channelwise tensor products and both symmetric contractions lowered to cuEquivariance `uniform_1d` kernels (eight plans, forward and VJP for each, format `/2`), and once in pure JAX (format `/1`, no custom calls). In FP64 the implementation agrees with the reference mace-torch 0.3.16 model layer by layer at the 1e-14 level, with a total energy difference of 5.8e-10 eV and a force difference of 1.4e-14 eV/Å [experiments/2026-12-03_mace_jax/RESULTS.md].

Three implementations of the same model were then run as the only force of the 306-atom water system (periodic, 1.5 nm): the two JAX exports through JaxForce, and openmm-ml 1.6 with mace-torch 0.3.16 as the incumbent route a user would take today. The model ran in FP32 in all three arms; the system used CUDA mixed precision, a 0.5 fs Verlet step in NVE, 500 warm-up steps, and ten rounds of 2,000 steps with the arm order shuffled each round. Ratios are paired by round against the cuEquivariance arm, with 95% intervals from 10,000 bootstrap resamples [experiments/2026-12-04_mace_fulda/RESULTS.md].

| Implementation | RTX 5090 (ms/step, median of 10) | Ratio to cuEquivariance arm [95% interval] |
|---|---:|---|
| JAX export + cuEquivariance `uniform_1d` (through JaxForce) | **1.914** | — |
| Pure JAX export (through JaxForce) | 6.575 | 3.439 [3.433, 3.445] |
| openmm-ml + mace-torch (PythonForce) | 26.80 | 14.02 [13.996, 14.052] |

No other process was on the GPU during the 30 timed segments, and each arm's range over ten rounds was below 1.3%. On the RTX 2080 Ti, an alternating smoke-level measurement (six rounds of 100 steps, same process) gave 6.607 ms per step with cuEquivariance and 38.311 without [experiments/2026-12-03_mace_jax/RESULTS.md].

Correctness was judged on seven frames per arm — two single-point configurations and five frames of a 500-step closed loop — against a reference computed in FP64 on the coordinates read back from each arm's own OpenMM Context, with the pure-JAX FP32 implementation as baseline and the criterion of twice the larger of baseline deviation and measured noise. The energy noise was taken as the larger of the spread across three Contexts and the largest spread observed over five Contexts × twenty evaluations. The cuEquivariance arm passed all seven frames (energy error at most 4.05e-3 kJ/mol, force error at most 3.45e-2 kJ/mol/nm against forces of magnitude up to 13,478), and its process imported neither JAX nor torch. The pure-JAX arm passed all seven. The openmm-ml arm passed all seven force checks (at most 3.93e-2) and exceeded the energy bound on one frame: 4.96e-2 kJ/mol against a bound of 4.71e-2, about four FP32 ulp of an interaction energy near −9.9e4 kJ/mol. The criterion was left as it was and the frame is reported as a miss. Three protocol differences in the openmm-ml arm are stated rather than hidden: its `precision='single'` option rejected the distributed model file (a fixed FP64 subgraph), so the model was rebuilt in FP32 from configuration and weights, its energies were taken as interaction energies and the atomic reference energies added back in FP64, and it converts eV to kJ/mol with a constant that differs from ours by a relative 3.3e-7. The arm using mace's own cuEquivariance acceleration through openmm-ml was not run, for lack of an environment on the RTX 5090 machine (【待补充】); the 14× comparison is therefore against the unaccelerated incumbent route, and the fair comparison of the two cuEquivariance routes is open.

A profiler caveat is recorded because it changed a result. With nsys's default trace, the cuEquivariance arm appeared to leave the GPU mostly idle; that trace does not expand the kernels inside a CUDA Graph. With `--cuda-graph-trace=node` the GPU is almost continuously busy in both arms. The same profile exposed a bug in our adapter: an `np.float64` scalar constant silently promoted the radial MLP and spherical harmonics to FP64 under JAX's 64-bit mode, visible as double-precision GEMMs dominating the time; all measurements made before the fix are marked as such in the experiment directory and none is used here. After the fix, no double-precision GEMM remains in either arm.

| Per step, steady state (`--cuda-graph-trace=node`) | RTX 5090, with cuEquivariance | RTX 5090, pure JAX | RTX 2080 Ti, with cuEquivariance | RTX 2080 Ti, pure JAX |
|---|---:|---:|---:|---:|
| Wall clock / GPU busy (ms) | 1.888 / 1.822 | 6.555 / 6.536 | 6.516 / 6.388 | 37.699 / 37.559 |
| cuEquivariance kernels (ms) | 0.803 (44.1%) | — | 2.186 (34.2%) | — |
| GEMM (ms) | 0.769 (42.2%) | 2.916 (44.6%) | 3.293 (51.6%) | 20.15 (53.6%) |
| Other XLA fusions and CUB (ms) | 0.211 | 3.582 | 0.847 | 17.35 |
| OpenMM (ms) | 0.039 | 0.039 | 0.062 | 0.061 |

[experiments/2026-12-04_mace_fulda/RESULTS.md, nsys section; experiments/2026-12-03_mace_jax/RESULTS.md, nsys section]. On the RTX 5090 the cuEquivariance arm averages 180 kernels per step. Assigning kernels to model parts by grid size (the edge axis has 31,674 slots, 15,837 pairs in both directions, so grids that are multiples of 495 are taken as per-edge work — an attribution by inference, not by mapping each kernel to its HLO) gives 0.803 ms for the two equivariant operations, 0.558 ms for per-edge XLA work, mostly the radial MLP and its backward pass, 0.279 ms for per-atom linear layers and the skip tensor product, 0.142 ms for scatter and compaction, and 0.039 ms for OpenMM. Three savings are visible and all are estimates, not measurements: about 20% of the edge slots are empty (the frames sampled have 12,486–12,669 pairs against a capacity of 15,837) yet take part in the computation; the radial MLP depends only on the distance and is evaluated once per direction although the two results are equal, worth an estimated 0.25 ms; and the skip tensor product multiplies a one-hot embedding of ten elements, nine of which are absent in water, worth an estimated 0.1 ms. With all three the step is estimated at about 1.3 ms. One of the three has since been implemented. Evaluating the radial MLP once per pair reduced the step from 1.903 to 1.785 ms on the RTX 5090 (6.2%, paired ratios 0.937–0.941 over three process-level repeats), about half of the estimate, and by about 14% on the RTX 2080 Ti; seven frames passed the same correctness criterion [experiments/2026-12-07_mace_pair_radial]. The table above predates this change. Using TF32 for the radial MLP may be faster still and would reduce accuracy; it has not been tried [same, section 每步时间构成与可砍项].

Startup cost was the price of the first working version and is now mostly removed. The cuEquivariance plans are compiled by NVRTC on first use: on the RTX 5090 (sm_120) replaying the eight plans took about 102 s per process, against 14 s on the RTX 2080 Ti, so the first Context took 235.6 s where the pure-JAX arm took 25.3 s and the openmm-ml arm 16.7 s. Two things reduced this. First, an undocumented environment variable of cuEquivariance-ops 0.10.0, `CUEQUIVARIANCE_OPS_U1D_ALGOS`, restricts the candidate algorithms the library tries; its exact meaning is unknown to us. With it set to 4 and the page cache warm, the first Context plus first evaluation took about 10 s on the RTX 5090 instead of 46–67 s, and about 4 s on the RTX 2080 Ti instead of 18 s; the first energy was bitwise the same for every accepted value of the variable (0–5) and the steady state did not change. Second, the remaining variance, 79 to 556 s across runs, was traced to cold reads of the runtime libraries over NFS (the python process sitting in an NFS wait for most of the startup); with local-disk copies of the six cuEquivariance, NVRTC, and cuBLAS libraries the first Context is stable at 10–17 s, with steady state and correctness unchanged (seven frames passed). Two alternatives were tried and failed: the library's NVRTC cache is unusable here (a cache hit either hangs at the first evaluation or fails with a CUDA driver error), and parallel compilation gave no gain inside the OpenMM process. The variable is set in the run scripts, not in the code, and must be revalidated after any upgrade of the library or change of model or architecture [experiments/2026-12-04_cueq_cache/RESULTS.md].

### 5.11 Composition example: a JAX potential with a compiled bias in one Context

The two execution paths meet in a single job. The 306-atom water system was run through `molink run` with the pair potential MLP in force group 1 and K collective variables with harmonic biases in force group 2 (K/2 distances and K/2 contacts, as in the DHFR benchmarks), where the bias region takes the KERNELCRAFT fused plan, the same plan unfused, or OpenMM-native Custom forces, against a baseline without bias. Correctness is reported in §2.4. Timing used the protocol of §5.2 on the RTX 5090: ten rounds of 2,000 steps, order shuffled each round, paired against the baseline arm, which ran at 0.446 ms per step [experiments/2026-11-27_jax_kc_combo/RESULTS.md, A4].

The first measurement, with one Context per arm, produced three negative overheads and an unfused K=2 region that cost more than the unfused K=8 one, which cannot be physical. The bootstrap intervals describe round-to-round variation inside one Context (±3–5 µs) and say nothing about a fixed difference between Contexts. A supplementary run therefore added two more baseline Contexts: three Contexts running the identical JAX potential with no bias differ by about 22 µs per step, and replacing a Context moved the same arm by tens of µs (unfused K=2 went from +52.0 to −16.2 µs; fused K=2 from +0.5 to +18.3). The fixed difference between Contexts on this system is of order ±20–40 µs, larger than the fused plan's overhead, and its cause was not investigated (interpretation: the JAX/PJRT section of each Context differs in execution or memory layout).

| K | KERNELCRAFT unfused | KERNELCRAFT fused | OpenMM-native |
|---|---:|---:|---:|
| 2 | +52.0 [+47.1, +56.8] / −4 | +0.5 [−5.5, +6.6] / +31 | −36.3 [−43.4, −30.8] / −41 |
| 8 | +24.4 [+20.0, +28.8] / +33 | +6.8 [+3.8, +9.4] / +10 | −9.2 [−12.5, −6.4] / +10 |
| 32 | **+217.3 [+213.1, +221.7]** / +231 | −23.4 [−27.1, −19.8] / −16 | **+194.1 [+189.8, +198.9]** / +203 |

Overhead in µs per step. First value: the first run against its baseline Context, with 95% intervals. Second value: the second run against the mean of the three baseline Contexts (435.5 µs per step), no interval.

Two conclusions survive both runs. At 32 collective variables the unfused region costs about +217 µs per step and the native forces about +194 µs per step, far outside the Context-to-Context difference. The fused plan's overhead at 32 variables falls inside that band in both runs, so this method bounds it only as small relative to the other two and does not resolve a number (DHFR measured +18.5 µs for the same size, §5.8, which is consistent). For K = 2 and 8 the three implementations differ by less than the Context-to-Context difference, and which is faster cannot be decided by this protocol; deciding it would require switching the bias inside one Context, which was not done (【待补充】 if the number is wanted). One-time costs in the same experiment: plan export 0.22–0.69 s, Context construction 0.47–2.83 s, the first force evaluation 0.213 s for the first Context (PJRT's first execution) and about 1 ms for the others, and 1,028 MiB of GPU memory for a process holding ten Contexts.

### 5.12 A complete biased job

The per-step numbers of §5.8 and §5.9 leave open what compilation is worth in a whole job, including readout, parameter updates, and checkpoints. We ran the twenty PTP1B variables of §5.9 as a steered job of 100,000 steps (200 ps) on an RTX 5090. The bias centers were updated every 500 steps and a checkpoint was written every 5,000. Each of the five rounds ran the four arms in shuffled order, each in a fresh process [experiments/2026-12-15_kc_full_job].

| Implementation | Job wall time (s) | Added to base | ns/day |
|---|---:|---:|---:|
| No bias | 20.97 | — | 824.0 |
| KERNELCRAFT fused | 22.10 | **+5.4%** | 781.8 |
| KERNELCRAFT unfused | 31.69 | +51.1% | 545.3 |
| OpenMM-native | 65.03 | +211.0% | 265.7 |

Values are medians. The fused arm's overhead ranged from 5.4% to 5.7% over the five rounds. Planning and calibration took 0.28 s. The added time per steady-state step was 11.4, 107.2, and 439.9 µs, in the same order as the paired measurements of §5.9 and 3–5 µs higher for the two compiled arms; the difference was not investigated.

A second job replaced the steering with a simple metadynamics rule, without tempering, on a two-dimensional torsion table (37 × 37) updated 200 times in 100,000 steps. The rule is a demonstration of table updates and not a sampling result. The compiled table bias added 18.9 µs per step and 8.8% to the job, against 26.4 µs and 12.2% for OpenMM's native tabulated function (three rounds) [experiments/2026-12-15_kc_table_bias]. With one two-dimensional table there is nothing to fuse, and the gain is correspondingly small.

### 5.13 Sharing edges between learned potentials

We placed two instances of the same model on one Force and varied what they share. All times are ms per step on an RTX 5090, medians of five interleaved rounds [experiments/2026-12-16_shared_edges §6–§8].

| Pair of models | Separate edges | Separate, concurrent | Shared edges, concurrent | Shared edge vectors, concurrent |
|---|---:|---:|---:|---:|
| Pair MLP, 306 atoms | 0.345 | 0.255 | 0.222 | **0.183** |
| Pair MLP, 2,448 atoms | 1.416 | 1.315 | 0.989 | **0.677** |
| DPA4, 306 atoms | 10.248 | 9.616 | 9.665 | **9.474** |
| MACE-OFF24 medium, 306 atoms | 3.754 | 3.415 | 3.427 | **3.305** |

The benefit depends on how much of a model's cost lies outside its network. For the light model on the larger system, sharing edge vectors halves the step relative to concurrent execution alone. For DPA4 and MACE, sharing only the edge list gives nothing once the models run concurrently, because the filtering of one model is hidden behind the computation of the other and a shared producer makes both wait. Sharing edge vectors still saves 1.5% and 3.2%, since it also removes each model's coordinate gather and gradient scatter. This is why the runtime measures the options instead of always sharing (§2.7). Our first analysis credited concurrency to sharing; the control with separate edges and concurrent execution corrected it.

Forces from the shared path agreed with separate evaluation within the bound of §4 in all cases. For the pair model, concurrent and serial execution with shared vectors were bitwise equal. Both members of each pair were the same model. Mixed pairs have been timed in two cases: two pair models with different cutoffs sharing the longer list went from 0.657 to 0.627 ms on an RTX 2080 Ti (306 atoms) [experiments/2026-12-22_compose], and DPA4 with MACE, without sharing, took 6.83 ms in sequence and 6.52 ms concurrently on the RTX 5090 [experiments/2026-12-23_fulda].

### 5.14 Multi-state energies, ML/MM, and multiple time steps

**Multi-state energies.** For alanine dipeptide in water (2,269 atoms) with MACE-OFF24 medium on the 22 solute atoms, the energies of twelve states and their derivatives took 3.8 ms on an RTX 2080 Ti, against 28.4 ms for setting each state and evaluating the whole System for energies only. On an RTX 5090 the times were 1.15 and 6.27 ms. Energies and derivatives agreed with the state-by-state reference to 7e-10 kJ/mol [experiments/2026-12-23_states; experiments/2026-12-23_fulda]. The saving comes from terms that do not depend on the parameter; a parameter in the PME charges would require one PME evaluation per value. Batching frames reduces the cost of eleven states with derivatives further, from 2.52 to 0.85 ms per frame at a batch of 64 on an RTX 2080 Ti [experiments/2026-12-23_derivatives_batch].

**ML/MM.** The larger test is the TYK2–ejm_31 complex with explicit water: 34,078 atoms, with the 32 atoms of the ligand described by MACE-OFF24 medium. The mixed energy equals the full force field minus the ligand's internal terms plus the model to 3.2e-4 kJ/mol, and the largest force difference is 0.42 of 2,252 kJ/mol/nm. These checks used the pure JAX export. Over 10 ps of NVE at 1 fs the total energy drifted by −1.75 kJ/mol/ps for ML/MM and −1.15 for the force field [experiments/2026-12-22_tyk2_mlmm].

| RTX 5090, 2 fs step | ms/step | ns/day |
|---|---:|---:|
| Force field only | 0.168 | 1028 |
| ML/MM, cuEquivariance export | 0.459 | 377 |
| ML/MM, pure JAX export | 0.735 | 235 |

**Multiple time steps.** With the split of §2.9 and a 2 fs inner step, evaluating the slow group every second step raised the throughput of the same system from 372 to 447 ns/day on the RTX 5090. Every third step was unstable, with coordinates becoming NaN. The split itself has a cost: evaluating both groups at every step gave 297 ns/day, because the two force groups are computed in separate passes [experiments/2026-12-23_tyk2_fe/out/mts_fulda.txt]. That measurement covered 4 ps per arm. Stability was tested in 1 ns NVE runs on an RTX 3090 from two starting points that share coordinates and differ in velocities [experiments/2026-12-24_mts_run].

| Energy drift (kJ/mol/ps) | Start 1 | Start 2 |
|---|---:|---:|
| Force field only | −1.340 ± 0.012 | −1.362 ± 0.016 |
| ML/MM, every step | −1.368 ± 0.028 | −1.363 ± 0.015 |
| ML/MM, slow group every second step | −1.566 ± 0.034 | −1.592 ± 0.035 |

Uncertainties are standard errors over ten 100 ps segments. Conventional ML/MM drifts like the force field. The split adds about 0.2 kJ/mol/ps, or 14–17%, and the total remains near 9 × 10⁻⁶ kT per ps and degree of freedom. The largest ligand bond deviations were similar in all runs (0.016–0.017 nm). Constant pressure, sampling distributions, and other systems have not been tested.

No free-energy result is reported. The machinery for a force-field to ML/MM correction exists and passes its unit tests; the calculation on this system has not been completed.

## 6 Related work

The measurements distinguish three costs. In the standalone KERNELCRAFT workloads, Graph replay alone yields at most 1.05×, while fusing small CV operators produces the larger step-time reduction (§5.3). Inside OpenMM, the relative cost also depends on the module's fixed overhead, which favors the native path at two CVs (§5.8), and on how much of a learned potential's cost lies in the network rather than in building its inputs (§5.13). Asynchronous execution addresses another cost by overlapping the module chain with the host force computation (§2.4).

An independently compiled JAX force can use CUDA Graph replay within its own runtime. In DPA4, compaction reduced the work presented to the fixed-shape executable and closed most of the gap to DeepmdForce on the RTX 5090. The RTX 2080 Ti result leaves hardware-dependent differences open (§5.1). A lagged observer has a different execution cadence. The MM-PBSA analysis takes about 85 ms per frame and runs every 5,000–25,000 MD steps, with a handoff of approximately 44 KB and an MD step time of about 120 µs. Its natural comparison is the application's asynchronous reporter (§2.4).

Engine extension points bracket the integration-cost story. CustomCPPForce-style C++ forces and TorchScript plugins provide places to compute, each with its own glue and overhead — our TorchScript comparison points (464 µs/step on 2080 Ti, +0.26 ms/step multi-group on 5090) make the cost concrete; openmm-plumed, the practical incumbent for enhanced sampling, is the thread-tuned baseline the contract path is measured against (1.90×–2.54× loop throughput), with its definitional differences noted. MDI standardizes driver–engine interaction at a different granularity; the contract's kind/timing/placement/framework axes are the finer-grained answer to the same integration question. The collaborating project's own manuscript covers the CV/bias library and the application layer; this paper's claims rest on the admission layer, the contract and runtime substrate, composition compilation, and the verification methodology, with the application-level numbers cited to their source. The shared JAX exporter and JaxForce are evaluated as MOLINK components in §2.5 and §5.1.

Machine-learning potentials reach OpenMM today mainly through openmm-ml, which evaluates a PyTorch or TensorFlow model from the simulation loop; the MACE family of foundation models is among its supported architectures, and cuEquivariance is the vendor library of CUDA kernels for equivariant operations that mace can optionally use (【待补充】: formal citations for openmm-ml, MACE, MACE-OFF24, cuEquivariance, e3nn, and JAX custom calls). Our measurement in §5.10 puts the unaccelerated openmm-ml route for one MACE model at 26.8 ms per step against 1.9 ms when the same model is exported once and its equivariant operations run on the vendor's kernels inside the host process. The comparison is not between competing libraries but between two ways of getting the same kernels into a simulation: through a Python model evaluated every step, or through an exported artifact that names the kernels it needs. What the artifact route gives up is the model's own framework at run time — the export is valid for one GPU architecture, the plan structure is fixed at export, and two models with different plans cannot share a process (§2.5).

The composition example of §5.11 adds a measurement that bears on how the compiled region should be judged. Where the host's own work is light, as in the DHFR benchmarks, the force region's overhead is measured cleanly. Where a learned potential dominates the step, the difference between two otherwise identical Contexts was of the same order as the fused plan's cost, so the compiled region's benefit is demonstrated against the unfused and native alternatives but not as an absolute number. The verification section's finding on continuation (§4) sets the terms for all of these comparisons.

## 7 Limitations and outlook

The compiler evaluation covers standalone synthetic workloads, force regions measured in OpenMM, and two complete jobs on one protein system. The compiled region excludes PME, constraints, and neighbor rebuilds. Predictions for group variables such as RMSD are calibrated by size and were within 0.96–1.13 of the measurement on the RTX 5090. The openmm-ES composite example illustrates an interface constraint. Some torsions feed a path CV inside the application's evaluation graph, so moving them to another module would also require moving their dependent path calculation or exposing the intermediate CV values.

Sharing across modules pays mainly for light models or large neighbor lists, and the gains for DPA4 and MACE are small. Except for one small case with two cutoffs, the edge-sharing measurements used two instances of one model. The runtime works on one GPU; multi-GPU execution is outside its scope.

The reduction layer has no weights that depend on coordinates, so smooth mixing of two potentials along a coordinate is not covered. ML/MM uses mechanical embedding. The link-atom treatment has been checked for consistency with the isolated model and not for accuracy at the cut. Multiple time stepping has one stable setting on one system over 1 ns, with a slightly larger energy drift, and a longer interval fails. Hessian–vector products are available for the JAX models and agree with double-precision references for the pair models and for MACE-OFF24 medium in an ML/MM system; they have not been timed on a GPU. Changing the learned region during a run and a completed free-energy calculation are future work.

The JAX force results cover three models, a matched DPA4 performance comparison on one GPU generation, and a matched MACE-OFF24 comparison on one GPU generation with a smoke-level measurement on the other. The remaining RTX 2080 Ti gap for DPA4 is unprofiled, and the tested GPU force path has run-to-run numerical variation. The custom-call route leaves four items open: the comparison with mace's own cuEquivariance acceleration; the remaining per-step savings identified in §5.10; a loader that could support several differently planned models in one process, which requires rewriting handles inside the artifact; and the dependency on an undocumented library variable, which should be replaced by a documented mechanism or pinned by version. Sidecar resource arbitration under MPS, validation across more GPU architectures, and the unexplained 2–6% memory-planner regression remain open (§5.7).

---

## 工作台账(投稿前删除;不属于正文)

### 证据台账(v6 新增行;v5 及更早的行在下面)

M = 实测。

| Claim | 证据 | 状态 |
|---|---|---|
| 力模块准入:pair_mlp、DPA4,两张卡;换库 / 改电荷拒跑;v4 与能量零点无关的检查 | 2026-12-07_h2_force_admission、2026-12-16_admission_loaded | M(5090 的登记还没按 v4 重做) |
| 完整作业 5090:融合 +5.4%、不融合 +51.1%、原生 +211.0%;5 轮中位数 | 2026-12-15_kc_full_job | M |
| 本地 MetaD(无回火,演示用)5090:表偏置 +18.9 对原生 +26.4 µs/步;作业 +8.8% 对 +12.2%;3 轮 | 2026-12-15_kc_table_bias | M |
| 二面角 CSE:C2 规模慢 25%,1536 / 512 快 2.4 倍;auto 四个规模都选对 | 2026-12-08_kc_torsion_cse、2026-12-16_kc_cse_auto | M(2080 Ti) |
| 组 CV 分组:5090 6.14 → 2.80 ms;Jacobi 修复 502.5 → 75.9 µs | 2026-12-16_kc_p2、2026-12-22_jacobi | M(前一项是修复前测的,没重测) |
| 三斜盒、设备错误回传;漏一项 −4.148 kJ/mol | 2026-12-09_kc_host_boundary | M |
| 共享边 / 边向量 / 并发,四组模型对,5090 | 2026-12-16_shared_edges §6–§8 | M |
| 错接六例:旧构建全部不报错,其中三例能量正确、力错(C3–C5) | 2026-12-22_edge_provenance | M |
| 自动选择与全扫最优一致;首次决策 3.6 / 13.0 s | 2026-12-22_compose | M(5090) |
| 归约层每步无额外开销 0.331 ms;`observe` 0.46 ms | 2026-12-22_reduction | M |
| 多状态 12 个:2080 Ti 3.8 对 28.4 ms,5090 1.15 对 6.27 ms | 2026-12-23_states、2026-12-23_fulda | M |
| 按批:11 个状态 2.52 → 0.85 ms/帧 | 2026-12-23_derivatives_batch | M(2080 Ti) |
| 换模块、内部状态、两次续跑差 5.7e-14 | 2026-12-23_replace_module、2026-12-23_lifecycle | M |
| TYK2 ML/MM 5090:0.459 / 0.735 / 0.168 ms(2 fs) | 2026-12-22_tyk2_mlmm | M |
| 多时间步:372 → 447 ns/day,隔 3 步 NaN(5090);1 ns NVE 两个起点,漂移大 14–17%(3090) | 2026-12-23_tyk2_fe/out/mts_fulda.txt、2026-12-24_mts_run | M |
| 链接原子:一处切键,二肽 | 2026-12-24_links | M(2080 Ti) |
| 链接原子:TYK2 整个残基,两处和三处切键 | 2026-12-24_residue | M(2080 Ti) |
| 径向 MLP 按对算:1.903 → 1.785 ms | 2026-12-07_mace_pair_radial | M |
| 单元测试 MOLINK 505、HamiltonianIR 305、KERNELCRAFT 471(2 跳过) | 2026-12-24_mts_lambda/out/unit/summary.txt | M(后两项没有重跑) |

### 收尾顺序(v6)

1. 正文引用文献(【待补充】),包括 rRESPA / 多时间步、链接原子、MBAR、模型集成。
2. 多时间步:1 ns NVE 已写入 §5.14;4080 正式测速(174 → 251 ns/天)与 100 ps 恒压对照见 2026-12-25_mts_npt,还没写进正文。
3. 图:三条贡献各一张。① 运行时与模块生命周期(画);② §5.13 四组模型对的分组条形图(数据齐);③ 归约层与 ML/MM(画,数据在 §5.14)。§5.12 完整作业可用条形图(数据齐)。
4. 篇幅:正文现在比 v5 更长。投稿前要压 §3.2、§5.3–§5.5、§5.9–§5.11,候选是移到补充材料。
5. 12-22 之后的代码还没提交,§2.7–§2.9、§5.14 的复现材料要等提交后才齐。

### 图表清单(v5)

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
| Tab.9(v5) | MACE-OFF24 medium 三臂:5090 计时 + 比值区间(§5.10) | 数据齐(mace_fulda 结论表) |
| Tab.10(v5) | MACE 每步时间构成 nsys,双卡 × cueq/naive(§5.10) | 数据齐(mace_fulda、mace_jax 的 nsys 节) |
| Tab.11(v5) | 组合示例 A4:K=2/8/32 × 三种 bias 做法,两次运行(§5.11) | 数据齐(jax_kc_combo A4、A4 补测) |
| Fig.13(v5) | MACE 首次启动:各取值下启动耗时与稳态速度;NFS 冷/热 | 数据齐(cueq_cache §3、§4) |

### 证据台账(v5 新增行在前;v4 及更早的行原样有效,路径同前)

| Claim | 证据 | 状态 |
|---|---|---|
| MACE 三臂 5090:cueq 1.914 / naive 6.575 / torch 26.80 ms/步;比值 3.439 [3.433, 3.445]、14.02 [13.996, 14.052];10 轮 × 2000 步,极差 <1.3% | experiments/2026-12-04_mace_fulda/RESULTS.md 结论表 | M |
| MACE 正确性:cueq 能量 ≤4.05e-3、力 ≤3.45e-2;naive 7 帧通过;torch 力 7 帧通过、能量 cubic 帧 4.96e-2 > 上限 4.71e-2(约 4 ulp) | 同上 正确性节 | M |
| torch 臂三处协议差异(FP32 重构模型、相互作用能 + FP64 加回 E0、eV 换算常数差 3.3e-7) | 同上 问题 2;`arms.py` 头注 | M |
| MACE FP64 逐层与 mace torch 一致(1e-14 量级;能量差 5.8e-10 eV、力 1.4e-14 eV/Å) | experiments/2026-12-03_mace_jax/RESULTS.md 已做且通过 2 | M |
| 2080 Ti 冒烟:cueq 6.607 / naive 38.311 ms/步(6 轮 × 100 步) | 同上 完整重跑节 | M(冒烟级) |
| nsys 双卡拆分;必须 `--cuda-graph-trace=node`;x64 提升 bug 及修正前的 `*_x64bug` 记录 | 同上 nsys 节;mace_fulda nsys 节 | M |
| 每步构成 803/558/279/142/39 μs,按 grid 推断归属;空槽约 20%、径向 MLP 重复、skip_tp 多算 9 种元素——全是估算 | mace_fulda 每步时间构成与可砍项 | D(估算) |
| 首次启动:235.6 s → `U1D_ALGOS=4` + 本地盘副本后 10–17 s;NVRTC 缓存不能用;并行编译无收益;NFS 冷读 79–556 s | experiments/2026-12-04_cueq_cache/RESULTS.md §1–§5;mace_fulda 启动开销 | M |
| `U1D_ALGOS` 取值 0–5 首次能量逐位相同;含义不清楚 | 同上 §3 | M / 含义未知 |
| B1 算子与梯度验收(两档容量);VJP 也是 1 个 `uniform_1d_cuda` | experiments/2026-12-03_cueq_probe/RESULTS.md B1、B2-1 | M |
| 导出器 `/2` 与加载器:4 处问题已修;负对照 3 种;pair_mlp、DPA4 导出逐字节不变;CPU 测试 24 passed | 同上 B2-2/B2-5 | M |
| 两个模型同进程:仅 batch 不同可共存;plan 结构不同则第二个被拒、第一个不受影响 | 同上 补测 1 | M |
| 能量噪声实测 1–2 ulp(极差 4.768e-7);"3 Context 噪声 = 0"是低估 | 同上 补测 3 | M(更正) |
| 组合示例 A1–A3:四臂退出 0;分组正确性全 PASS;两处界退化为 0;同历史两次不逐位;读回 checkpoint 逐位;k×3 经 checkpoint 带过去 | experiments/2026-11-27_jax_kc_combo/RESULTS.md A1–A3 | M |
| 组合示例 A4:32 CV 不融合 +217.3/+219.3、原生 +194.1/+188.9 μs/步;三个 none Context 差约 22 μs/步 | 同上 A4、A4 补测 | M |
| 续跑分叉:纯 OpenMM 复现;C1/C2 逐位;C3/C4 Verlet +1 步 2.35e-9 nm;隐藏状态未定位 | experiments/2026-11-27_resume_divergence/RESULTS.md | M |
| 二进制帧:编码 10.00 → 0.23 ms、解码 3.32 → 0.007 ms;副本测试 47 passed | experiments/2026-11-27_boundary_binary/RESULTS.md §2–§3、§5、§6 | M |
| 只传改过的段:0.531 → 0.282 ms(2080 Ti);与整表新建 Context 逐位相同 | 同上 §5.2 | M(5090 未测) |
| openmm-ES 全栈:G2 每边界折合约 228 μs/步(只有 C2 约 236,0.8.20 约 357);checkpoint G0/G1/G2 4.7/5.0/4.7 ms | 同上 §6.1 | 对方报告(未核实) |
| 续跑回退、force_provider 中断两处 runtime 缺陷 | docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §1 | 已修 2026-12-07(2026-12-07_resume_fixes) |
| **【待补充】** torch_cueq 对照臂 | 需要能在 host-b 上 import cuequivariance_torch 的环境 | 未做 |
| **【待补充】** 组合示例同一 Context 内切换 bias 的计时;A2 退化界的处置 | 等用户定 | 未做 |
| **【待补充】** 正文引用文献(openmm-ml、MACE、MACE-OFF24、cuEquivariance、e3nn、JAX custom call、OpenMM checkpoint 语义) | — | 未做 |
| 路线 B 复现材料:正式代码已提交;MACE 适配器已移入 `molink/jaxmlp/models/mace.py` | `docs/INDEX.md` §2 | 已关(v6) |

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
| 二面角挪不进 P2(cvpath 输入;M-B 不许模块互读 CV);CVPATH 计划收益上限 1–2%(推断) | docs/PLAN_2026-11-25_KC_CVPATH.md;docs/archive/handoffs/HANDOFF_2026-11-25 §3.0(对方读代码所得,未核实) | D |
| 2080 Ti 上压实版仍慢约 1.8 倍,未拆 | docs/archive/handoffs/HANDOFF_2026-11-25 未确认 | 未解释 |
| 宿主内融合:32 CV +18.5 µs vs 原生 +391.0 / 不融合 +254.1(5090);发射恒 4/6 | experiments/2026-11-20_md_force_region/RESULTS.md §3 | M |
| K=2 负例:原生 +5.3 < 融合 +10.1 µs;固定开销解剖 | 同上 §3 | M |
| 宿主判据:一阶舍入上界 10/10 双卡;判据两次失败的方法学记录 | 同上 §2、§2.1 | M |
| 三方选择与实测最快全一致(K=2/8/32,长计时 + 自跑分支) | experiments/2026-11-22_md2_foundation/RESULTS.md §5、§6 | M |
| FL-5 黑盒、CSE(pair 72/65)、自跑 benchmark、按机器逐字段标定缓存;78 计划逐字节不变;300→342 passed | 同上 §0–§2 | M |
| 预测偏差:standalone 偏低 8–12%、Context 内不融合偏高 18–22%(未解释) | 同上 §1(D4)、§5 | M(如实报) |
| 准入闭环:admitted 14.9–19 s、平移 3.8e-15、A/B 21 列逐位、retire 后退出 2(HI-PLG-008) | experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md | M |
| 平移担忧被实测否定(recenter_com;能量逐位 0、margin ≤1.4e-14) | 同上 H1-1 | M(更正 v2) |
| DeterministicForces 默认关导致 A/B 首次不一致(判别性检查) | 同上 H1-6 | M |
| HamiltonianIR 282 passed(ADR-006/-007);molink 191 passed | docs/archive/handoffs/HANDOFF_2026-11-18;INDEX §4 | M |
| runtime R1/R2 提取 + 回归(崩溃重放恰好一次、背压 peak≤8、续跑逐字) | molink/runtime/EXTRACTION.md;tests/runtime | M |
| openmm-ES R5 生产采用 molink.runtime(子类) | 对方报告(docs/archive/handoffs/HANDOFF_2026-11-20) | 对方报告 |
| DPA4:jax_dpa4 72.2/14.2 vs DeepmdForce 14.3/5.0 ms/步;适配器端到端 + molink run 400 步续跑 | experiments/2026-11-19_dpa4_*、jax_probe_* | M |
| M-B:+18 µs/Force、+16 µs/表;真实双模块 mixed+double 5 情形逐位 | experiments/2026-11-20_mb_step0_kforce、mb_impl、2026-11-22_mb_real_multimodule | M |
| M-A 第 0 步:发射不在关键路径,≤2 µs(<1.5%),判不值得做 | experiments/2026-11-20_ma_launch_share | M |
| q6 CSR 745→~200、墙钟 1082→535;readout 225→18 ms;PTP1B C5 386→282 | 对方报告(INDEX §6.2 2026-11-22 对表) | 对方报告 |
| 编译区域对完整采样作业的贡献 | 2026-12-15_kc_full_job | 已做(v6 §5.12) |
| force_provider 准入类别(MLP:阈值/多输出/零点/耦合) | 2026-12-07_h2_force_admission | 已做(v6 §2.1) |
| A3-MPS;DRAM bytes;JAX 小 CV 臂 / HLO 计数;M-B single/5090/性能 | 未做 | 待办 |
