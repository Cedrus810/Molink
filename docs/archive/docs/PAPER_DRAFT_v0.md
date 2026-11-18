# 论文草稿 v0(2026-11-15,ZCode 窗口)

> **已封存(2026-11-16,用户"你清理清理 我叫你清理文档")。不读、不当现状;见 `docs/archive/README.md`。**

> **这是什么**:Paper M(底座)+ Paper A(编译)合成一篇的期刊长文草稿。英文正文(CPC 体例),中文状态标注。
> **规矩**:每个数字后面跟证据路径(`experiments/…`);没跑的数字一律 `TODO[V1-x]` 占位,**禁止先写后补猜数**。
> 投稿目标:CPC 首选,JCTC 备选。系统名:MOLINK(底座)/ KERNELCRAFT(编译器)。
> 状态标记:`[M]`= 已实测(带出处);`[D]`= 设计/机制描述(对应代码与文档);`TODO[...]`= 等该批次数据。

---

## Title(候选)

1. Contract-Based Module Integration and Physics-Constrained Execution Compilation for Composable Molecular Simulation
2. MOLINK: A Molecular Simulation Substrate where Modules Stay Independent and the Compiler Pays for Composition

## Abstract(草稿,数字待 V1-7/2b 补全)

New simulation methods are typically developed as independent modules, yet composing several of them into a single simulation multiplies kernel launches, synchronizations, and intermediate global-memory traffic, and burdens each author with integration glue. We present a substrate for molecular simulation built on two cooperating layers. (i) A declarative module contract — spanning module kind (force / observer), timing policy (same-step / lagged), process placement (in-process / sidecar), and framework (C ABI / JAX worker) — admits externally developed methods into a production host without per-combination glue. (ii) A physics-constrained execution-graph compiler that partitions the composed step: domain legality rules derived from physical effect and state conventions decide what must not change, while fusion, CUDA-graph replay, and memory planning optimize what can; illegal fusions are rejected with rule-level diagnostics, and every accepted transformation is gated by a numerical-identity comparison against unfused execution. On umbrella-sampling workloads hosted in OpenMM, a bias module integrated under the contract adds 13 µs/step versus 464 µs/step for a TorchScript path (≈35×, RTX 2080 Ti). On synthetic steps with 32 GPU-local collective variables, compilation reduces kernels per step from 91 to 14 and step time by 1.98× (RTX 2080 Ti) / 2.69× (RTX 5090) at N=1000, with fused-vs-unfused deviations ≤ 2.7e-15 attributable per operator. `TODO[V1-4..V1-7]`(graph/planner 臂、负例、摊销);`TODO[2b]`(同一宿主内 unfused→fused 端到端)。We characterize where composition compilation pays and where it does not, and treat physical correctness — not only speed — as a first-class experimental outcome.

---

## 1 Introduction

**Problem.** New algorithms for molecular simulation are usually developed as independent modules: a biasing engine, an analysis pipeline, a machine-learned potential, a restraint library. When several of them enter the same simulation, the composition itself becomes the bottleneck: each module launches its own kernels, synchronizes, and round-trips intermediates through global memory; each author writes integration glue (process management, GPU sharing, timing conventions, versioned parameter submission) that solves the same problems again. The cost of composition is paid by module authors, once per combination.

**Thesis.** It need not be. Modules should remain independently developed; the cost of composition should be carried by a substrate and a compiler:

> Modules stay independent; the compiler, not the author, pays the cost of composition.

Concretely, we ask: given only the computation's data dependencies and state/effect conventions — declared once per module, not hand-tuned per combination — can a system automatically generate a more efficient execution plan, such that (i) modules can still be developed independently and attached incrementally to a production MD engine, (ii) the difference between fused and unfused execution is numerically attributable, item by item, and (iii) engine-owned kernels that are already optimal remain usable as explicit opaque boundaries?

**Why existing mechanisms do not answer it.**

- *Generic compiler stacks fuse what they can trace.* XLA/JAX fusion is strong inside a single world: the whole computation must live in one framework's graph [D: RFC §23, JAX-MD]. Production MD hosts (OpenMM, GROMACS) do not move wholesale into such a framework; across framework and process boundaries, fusion simply stops. Our claim is not that we fuse better than XLA, but that fusion must be available *where the modules actually are* — incrementally attached to a production host — with legality derived from physical semantics rather than arithmetic shape alone.
- *MD engines optimize their own internals.* GROMACS employs CUDA graphs and hand-fused halo kernels inside the engine [D: RFC §23.1–23.2]; userspace module combinations (PLUMED/Colvars-style multi-CV setups) sit outside these optimizations.
- *Deep-learning bridges trade generality for overhead.* A TorchForce path for the same CV workload costs ~35× more per step than a contract-integrated module in our measurements [M: experiments/2026-11-03_perf_overview/RESULTS.md].

**Contributions.**

1. A declarative contract and substrate for module integration (kind × timing × process × framework), with two externally developed projects integrated end-to-end: a force-path CV/bias engine (openmm-ES) and — `TODO[R1]` — an asynchronous analysis observer (JAXPBSA), which occupies the opposite corner of every contract axis.
2. A physics-constrained execution-graph compiler for the composed step: effect/state IR, fusion legality with rule-level rejection (FL-1…FL-4), template-based lowering, CUDA-graph execution `TODO[V1-4]`, memory planning `TODO[V1-5]`, and a cost model with a required negative example `TODO[V1-6]`.
3. A verification methodology in which physical correctness is a first-class outcome: static verifier rules with a defect-injection matrix, per-fusion numerical-identity gates, byte-reproducible plan layer, and a tolerance policy with calibration history.
4. An evaluation that separates the contributions of integration, fusion, graphs, and memory planning on two GPU architectures, and characterizes the boundary where composition compilation stops paying (speedup collapses toward 1.1× as N grows and a single physical kernel dominates).

## 2 The contract and substrate (MOLINK)

`[D: docs/CONTRACT_v0.2.md; ABI_MODULE_LOADER_DESIGN.md; MERGE_KOKKOS_PLAN.md §3; NEIGHBOR_LIST_DESIGN.md]`

### 2.1 Contract axes

Four axes span the design space of module integration:

| Axis | Values (current) | Occupant |
|---|---|---|
| kind | force_provider / observer | openmm-ES CV+bias / JAXPBSA ΔG `TODO[R1]` |
| time_policy | same_step / lagged (step-aligned, bounded) | openmm-ES / JAXPBSA `TODO[R1]` |
| process | in_process (.so in host context) / sidecar (worker + MPS) | openmm-ES / JAXPBSA `TODO[R1]` |
| framework | native C ABI / JAX worker | openmm-ES `libost_geom_bias.so` / JAXPBSA `TODO[R1]` |

The two external projects occupy opposite corners on every axis; the substrate is therefore not a wrapper around one project's shape. (This 2×4 matrix is Fig. 2.)

### 2.2 In-process force path

- Generic C-ABI module loader: modules load by manifest (declared buffers, per-particle parameter meaning), read standard host buffers (positions, box, tables), and are scheduled inside the OpenMM force evaluation — no engine rebuild, no per-module host code [D: ABI_MODULE_LOADER_DESIGN.md].
- Bias tables (path B): host-updated tables read through a standard buffer; parameter updates take effect at the next force evaluation [M: smoke, same doc §2.9].
- Neighbor-list service: the host engine's neighbor lists are converted to pair lists served to modules; conversion costs 22 µs/step (2080 Ti) / 15 µs (RTX 5090) independent of list size, and pays off from L≈64 pairs (3.3–3.8× vs all-pairs at L=256) [M: experiments/2026-11-10_neighbor_perf/RESULTS.md]. Downstream consumer measurements (hydration CV): +0.058 vs +0.142 ms/step at L=256 on RTX 5090 [M: openmm-ES/experiments/2026-11-11_molink_neighbor_hydration/RESULTS.md,对方报告].

### 2.3 Measured cost of integration

Umbrella φ/ψ bias on DHFR (mixed precision), same card and run: TorchForce +0.464 ms/step vs contract-integrated module +0.013 ms/step (≈35×, RTX 2080 Ti); +0.246 vs +0.0034 (≈72×, RTX 5090); full step 0.750→0.299 ms (2080 Ti) [M: experiments/2026-11-03_perf_overview/RESULTS.md; 2026-11-04_fulda_5090/RESULTS.md]. Parity of the integrated module against the native TorchScript path is within noise [M: openmm-ES/experiments/2026-11-05_molink_m1/RESULTS.md,对方报告].

## 3 Execution-plan compilation (KERNELCRAFT)

`[D: docs/KERNELCRAFT_*_V0.md; KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md]`

### 3.1 IR and legality

Five-level IR; the verifier enforces R-01…R-09 (units, precision, shapes, state versions, parameter epochs, read/write/atomic conflicts, relative force order, RNG/side effects) with 55/55 checks passing and an 11/11 defect-injection matrix (each rule has a negative test) [M: experiments/2026-11-13_kernelcraft_v0_batch5/RESULTS.md]. Fusion candidates (batch and chain) are filtered by FL-1…FL-4: physical-ordering edges, global-reduction boundaries, contraction acyclicity, and user constraints (no_fuse / no_reorder / deterministic); rejections cite the rule [M: experiments/2026-11-14_kernelcraft_v1_2_fusion/RESULTS.md]. An RMSD observer, for instance, is *kept* as a separate reduction stage — the system demonstrates knowing where to stop.

### 3.2 Lowering and execution

- Template instantiation lowering (shared-gather geometric CV families: batched distance/contact; torsion variants `TODO[2b]`), with fallback to unfused kernels on table miss [M: experiments/2026-11-14_kernelcraft_v1_1_templates/RESULTS.md; energies/records bitwise-identical to baseline, forces ≤ 3.3e-16].
- Fused execution (op codes, group contraction in topological order, per-instance trace reconciliation) [M: experiments/2026-11-14_kernelcraft_v1_3_fused/RESULTS.md; identity gate vs unfused ≤ 2.7e-15 including per-operator energy components; kernels/step 91→14 at K32].
- CUDA-graph executor: static capture / instantiation / replay, update separated from rebuild, independently switchable; design question: one-sync-per-step + device-guard checks under graph replay `TODO[V1-4]`.
- Memory planner: liveness → arena, alias legality, stable addresses for graphs `TODO[V1-5]`.
- Cost model v1 with a *required negative example* (register-spilling fusion that the model rejects) `TODO[V1-6]`.
- Determinism policy is explicit (cf. CCCL's not_guaranteed / run_to_run / gpu_to_gpu modes) rather than fastest-by-default [D: RFC §23.7].

## 4 Verification methodology

Correctness is reported as a first-class outcome, alongside speed:

1. Static verifier with defect injection (11/11) [M: batch5].
2. Numerical oracle: GPU kernels vs CPU oracle ≤ 2.7e-15 (per-architecture builds, sm_75/86/89/120) [M: experiments/2026-11-13_kernelcraft_v0_batch3/RESULTS.md]; cross-check vs OpenMM 8.6.1 Reference ≤ 4.3e-15 [M: batch5].
3. Identity gates: every accepted transformation (template instantiation; each fusion) is compared against unfused execution item by item — energies, forces, per-operator components — with deviations attributable and bounded by a tolerance policy carrying calibration history [M: v1_1, v1_3; tolerance/kernelcraft-v1/base.json].
4. Byte-level plan reproducibility: the plan layer dumps deterministically (plan.ir.json/.dot) and is diffable across runs [D: D-6].
5. Long-run statistical checks with honest caveats: block-mean drift CIs are unreliable on chaotic PBC systems (documented, not hidden) [M: v0_1_lj RESULTS,遗留].

## 5 Evaluation

### 5.1 Flagship: one host, three execution regimes (openmm-ES umbrella, DHFR mixed, φ/ψ bias)

| Regime | Integration cost | Overhead vs plain MD (µs/step, 2080 Ti / 5090) | Kernels/step | Numerics |
|---|---|---|---|---|
| TorchScript (TorchForce) | rewrite in TorchScript | 464 / 246 | — | parity baseline |
| Contract-integrated, unfused | module manifest | 13 / 3.4 [M: perf_overview, fulda_5090] | per-module | parity within noise [M: M1] |
| + compiled & fused (multiple modules) | same | `TODO[2b]` | `TODO[2b]` | identity gate `TODO[2b]` |

Rows 1→2: integration does not cost performance. Rows 2→3: composition gets compiled away. `TODO[2b]` 是全文最关键的一个空格:φ/ψ(+torsion 模板)+ hydration + bias 表组合,挂 MOLINKForce,KC 编译 vs 逐模块 enqueue,复用第 2 行当 B1。

### 5.2 CV scaling and fusion (synthetic steps; grid + bonds + cutoff LJ + VV + K CVs)

Workloads: C0–C3 (bias, contact, RMSD observer) and K0/K2/K8/K32 CV scans; N=1000/4096/10648; p50 of 2000 steps × 3 repeats; 2080 Ti (sm_75) and RTX 5090 (sm_120) [M: v0_batch6, v1_0_baseline RESULTS]. At K32 N=1000, CV-class operators already dominate: 58% (2080 Ti) / 72% (5090) of per-step GPU time [M: v1_0_baseline].

| Config (logical/actual kernels) | B1 unfused, 2080 Ti | fused (B3), 2080 Ti | B1, 5090 | fused (B3), 5090 |
|---|---|---|---|---|
| K0 (8/11) | 0.303 ms | 0.303 [M: v1_3] | 0.115 | 0.115 |
| K32 (40/91) | 0.668 | 0.333 (1.98×; 91→14 kernels) [M: v1_3] | 0.357 | 0.132 (2.69×) [M: v1_3] |
| K32, N=4096 | 3.603 | 3.28 (1.10×) [M: v1_3] | 1.316 | 1.10 (1.20×) [M: v1_3] |

Reading: fusion pays where launch-bound small operators dominate and stops paying when a single physical kernel (LJ at large N) dominates — this boundary is a *result*, presented as such (Fig. 5/6).

### 5.3 Ablation matrix `TODO[V1-7]`

B1 unfused / B2 +graph `TODO[V1-4]` / B3 fusion [M] / B4 fusion+graph `TODO[V1-4]` / B5 +memory planner `TODO[V1-5]`; × {N, K} × {2080 Ti, 5090}. Reported per cell: p50/p95, kernels/step, graph node count, DRAM bytes, registers/spill, occupancy (ncu/nsys), memory peak, compile+warm-up cost and amortization step count (Q6), correctness columns from §4. Negative example row: register-spilling fusion rejected by cost model `TODO[V1-6]`. JAX/XLA reference arm (same CV workload under jax.jit) `TODO[决定]` — 用于把“与 monoworld 编译的对照”从口说变成数据;若 JAX 更快,如实报告差值与归因。

### 5.4 Generality cases

- openmm-ES (force path, same-step, in-process, C ABI): fully integrated [M].
- JAXPBSA (observer, lagged, sidecar, JAX): design + `TODO[R1]` integration smoke; acceptance = per-frame ΔG equal to its own synchronous entry point, overhead no worse than its current MPS result, and a count of glue lines removed. 若 R1 被对面拖延,本节降级为“in-progress case”,不影响 §5.1–5.3。

### 5.5 Verification outcomes table

55/55 static checks; 11/11 defect injections; oracle ≤ 2.7e-15; OpenMM Reference ≤ 4.3e-15; template instantiation bitwise (forces ≤ 3.3e-16); fusion identity ≤ 2.7e-15; suite 179 passed / 2 skipped [M: 各批 RESULTS]。

## 6 Related work

- **MD engines**: GROMACS CUDA graphs & GPU-initiated communication fusion [D: RFC §23.1–23.2] — engine-internal, not user-module composition. OpenMM custom forces / TorchForce — the bridge we measure at 35–72× overhead for small operator compositions.
- **Enhanced-sampling CV stacks**: PLUMED, Colvars — the incumbent for many-CV setups; CVs largely evaluated off the hot GPU path; our workload K-scan is precisely their regime. (对比实验若加 PLUMED/Colvars 臂,归这里。)
- **Differentiable / compiled MD**: JAX-MD, DMFF, TorchMD — monoworld compilers; strong inside one framework; discussed in §1. JAX MLP as force module via export+PJRT is future work unifying both views [D: docs/JAX_MLP_DESIGN.md].
- **Domain-specific fusion & GPU compilation**: Futhark, Lift, TVM/XLA — legality from arithmetic semantics; ours from physical effect categories; complementary rather than competing.
- **Determinism**: CCCL determinism modes [D: RFC §23.7] — we make the policy explicit per operator/plan.

## 7 Limitations and outlook

Synthetic workloads for the compiler study; single GPU; no PME/constraints in the compiled region (V2); sm_86/89 compiled but unmeasured; the speedup boundary at large N is stated, not hidden; JAX/XLA arm pending. Outlook: neighbor lists, constraints, PME as opaque-region operators; multi-state/λ workloads (W4); JAX force modules as compilable front-end.

---

## 图表清单(计划)

| 编号 | 内容 | 状态 |
|---|---|---|
| Fig.1 | 底座+编译器总架构(合同轴 → 装载 → IR → 计划 → 执行) | 画 |
| Fig.2 | 项目 × 合同轴覆盖矩阵(openmm-ES / JAXPBSA / MLP-future) | 画(§2.1 即数据) |
| Fig.3 | 融合示例:K32 一步 IR 前后(91→14),标出被拒的 RMSD 边界 | 数据已有(plan dumps) |
| Fig.4 | K0→K32 步长曲线,B1 vs fused,双卡 | 数据已有 |
| Fig.5 | 消融 B1–B5 条形图 | TODO[V1-7] |
| Fig.6 | speedup vs N 边界曲线(1.98→1.10) | 数据已有 |
| Tab.1 | 旗舰表(§5.1) | 第 3 行 TODO[2b] |
| Tab.2 | 验证结果汇总(§5.5) | 齐 |

## 证据台账(claim → 实验 → 状态)

| Claim | 证据 | 状态 |
|---|---|---|
| 合同接入不牺牲性能(35×/72×) | 2026-11-03_perf_overview、2026-11-04_fulda_5090 | M |
| 模块对拍(TorchScript 路径) | openmm-ES 2026-11-05_molink_m1(对方报告) | M(对方) |
| 融合收益 1.98×/2.69×、91→14 | 2026-11-14_v1_3_fused | M |
| 身份 gate ≤2.7e-15 | v1_3、batch3、batch5 | M |
| CV 主导区间存在(58%/72%) | v1_0_baseline | M |
| 邻居表服务 | 2026-11-10_neighbor_perf | M |
| Graph 臂 B2/B4 | V1-4 | TODO |
| Planner 臂 B5、显存峰值 | V1-5 | TODO |
| 负例(cost model 拒绝) | V1-6 | TODO |
| 消融矩阵 + profiling | V1-7 | TODO |
| 旗舰表第 3 行(宿主内融合) | 2b | TODO(**全文关键空格**) |
| JAXPBSA 第二案例 | R1 + 接入 | TODO |
| JAX/XLA 对照臂 | 未定 | TODO[决定] |

## 填空顺序(建议)

1. 现在:§1–4、§6 定稿级修改(无数据依赖)。
2. V1-4 完成 → §3.2/§5.3 graph 臂;V1-5 → planner 臂;V1-6 → 负例行。
3. **2b 一批做完立刻填 Tab.1 第 3 行**——它决定 abstract 与 intro 的最终口吻(叙事是否成立看这个数)。
4. V1-7 → Fig.5、§5.3 全表;JAX 臂决定后补 §5.3 末行。
5. R1/JAXPBSA → §2.1/§5.4;被拖延则降级,不阻塞投稿主体。
6. 全部数字过一遍证据台账,再请用户通读定稿。
