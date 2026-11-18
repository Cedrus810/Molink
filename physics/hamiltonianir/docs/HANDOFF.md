# HANDOFF — 交接与审计指南

> **2026-11-13 续接入口**：当前整体设计见 [PROJECT_DESIGN.md](PROJECT_DESIGN.md)，
> 最近文档更新见 [HANDOFF_2026-11-13.md](HANDOFF_2026-11-13.md)。
> 下文保留 2026-10-26 的声明与复跑命令；历史数字和工作区状态按当时记录理解。

> **日期**:2026-10-26(基础设施补强批次同日完成)
> **状态**:M0–M4 + WP6 代码全部落盘;**逐 Gate 停等被用户明确跳过**,全部验收证据在此集中列出,供事后审计。基础设施补强批次(autotuner、编译缓存、MIR 执行引擎、设备接口、独立 oracle、Reference 平台 parity、三篇文档、CI)亦完成,见 §6。
> **审计入口**:本文档给出"声明 → 证据 → 复跑命令"三元组。每条声明都可以用一条命令独立复核;复核不出 = 声明作废。
> **环境承诺**:全程零安装(ADR-001),解释器 `/home/ruigengji/miniforge3/envs/openmm_dev/bin/python` 未被写入;**未做任何 git 操作**(无 init/commit/push),目录尚未版本控制。

---

## 0. 一分钟总览

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
cd /home/ruigengji/HamiltonianIR
$PY -m pytest                          # 145 passed, 0 failed
$PY scripts/make_m0_evidence.py        # 重建 M0 证据,应逐字节一致
$PY scripts/make_m1_m4_evidence.py     # 重建 M1–M4 证据 + summary
$PY scripts/make_infra_evidence.py     # 重建基础设施证据(autotuner/缓存/MIR/oracle)
$PY scripts/export_schema.py --check   # schema 防漂移应报 in sync
$PY benchmarks/run_benchmarks.py       # 基准(仅基础设施,无性能声明)
```

| 里程碑 | 交付 | 声明强度 | 证据 |
|---|---|---|---|
| M0 Interpreter | schema+单位+核心对象+算子+参考解释器+导数+哈希+验证规则+corpus+CLI | 完整,含 M0 Gate 六项 | `evidence/m0/` |
| M1 OpenMM parity | CustomBondForce 适配器 + capability 矩阵 | **同语义对照,机器精度** | `evidence/m1/` |
| M2 验证引擎 | fuzzer + delta debugger + 带标注缺陷库 | 检出 4/4,误报 0,100 种子 0 发现 | `evidence/m2/` |
| M3 MIR+Passes | 计算图 + pass 框架 + 3 安全 pass | 违规 pass 被拒,有 provenance | `evidence/m3/` |
| M4 JAX | 第二可微路径 + autograd 校验 | parity ~1e-15,autograd ~1e-16 | `evidence/m4/` |
| WP6 | 逐项 profiler + benchmark 驱动 | 仅基础设施,**无任何性能声明** | `benchmarks/results/latest.json` |

---

## 1. 逐条审计清单(声明 → 证据 → 复跑)

### M0

| # | 声明 | 复核方式 |
|---|---|---|
| M0-1 | 17 个错误码全实现且确定 | `docs/semantics.md` §5 契约表;`tests/unit/test_schema.py`、`test_units.py` 逐码断言 |
| M0-2 | schema 单一事实来源,防漂移 | `$PY scripts/export_schema.py --check` → "in sync";`test_schema.py::test_schema_export_in_sync` |
| M0-3 | 单位换算正确(kcal/mol→kJ/mol 精确 4.184 等) | `test_units.py`,期望值来自精确定义与 CODATA-2018(注释注明) |
| M0-4 | 参考解释器能量/力 golden 值正确 | `test_operators_and_interpreter.py`:σ 处 LJ=0、2^(1/6)σ 处 U=−ε、Coulomb 闭式、min-image 47.34228515625(全部手算可验) |
| M0-5 | corpus 与**独立**实现一致 | `tests/corpus/test_corpus.py::_naive_energy`:纯标量双循环 oracle,与向量化 kernel 不同代码路径 |
| M0-6 | F=−∇U 与 dU/dλ 经有限差分互检 | 策略 `tolerance_policies/force_fd_v1.json`(阈值 1e-6,实测 8.4e-10 / 5.2e-13);`tests/properties/test_force_gradient.py`;5 点格式理由见 ADR-003 |
| M0-7 | 内容哈希置换不变、语义敏感 | `test_serialization.py::test_permutation_invariance` / `test_semantic_change_changes_hash` |
| M0-8 | 缺陷检出 3/3、零误报 | `evidence/m0/defect_report.json`;`hamir reproduce evidence/m0/reproducers/case_0001.json` → "reproduced"(exit 0) |
| M0-9 | 证据复跑确定(无时间戳) | 跑两次 `scripts/make_m0_evidence.py`,diff manifest 应为空 |
| M0-10 | README 一条命令链可复现 | `tests/unit/test_cli.py::test_full_readme_chain` + 手跑 §0 命令 |

### M1(OpenMM)

| # | 声明 | 复核方式 |
|---|---|---|
| M1-1 | parity 达机器精度(10 用例:demo λ∈{0,.5,1}、corpus、随机小体系,真空+PBC) | `evidence/m1/parity_report.json`(实测能量 5.6e-17、力 1.2e-15;阈值 1e-10);`tests/cross_backend/test_openmm_parity.py` |
| M1-2 | PBC 最小镜像语义正确(关键!) | **ADR-002 记录了 OpenMM NoCutoff 不做 min-image 的实测**;适配器用 CustomBondForce+usesPBC,跨界 pair 闭式验证 −173.669320 |
| M1-3 | capability 拒绝不静默近似 | `check_capability` 码 HI-CAP-003;`test_capability_rejection_on_unknown_operator` |
| M1-4 | capability matrix 与实现一致 | `evidence/m1/capability_matrix.json`(逐格有测试或拒绝码支撑) |

### M2(验证引擎)

| # | 声明 | 复核方式 |
|---|---|---|
| M2-1 | fuzzer 100 种子全过、零发现、可复现 | `evidence/m2/fuzz_campaign.json`;`test_fuzz_campaign_60_seeds_clean`、`test_fuzz_cases_are_reproducible`。**注意**:若你加大种子范围跑出发现,按设计这是"该调查的信号",不是需要静音的失败 |
| M2-2 | delta debugger 保失败归约 | `evidence/m2/reduction_demo.json`(6 粒子 → 2 粒子 1 项,失败保持);归约器有防"删掉缺陷当修复"的判据(reducer/delta.py `_criterion_factory`) |
| M2-3 | 缺陷库 8 类:M0 可声明 4/4 检出、清洁对照 0 误报、4 类如实标 future 不冒领 | `evidence/m2/defect_suite.json`;`tests/defect_injection/test_m2_suite.py::test_defect_suite_acceptance` |
| M2-4 | 每缺陷带 §5.1 五元组标注 | `validation/fuzzing/defects.py::DEFECT_LIBRARY`(failure_class/expected_rule_ids/seed/smallest_known_case;repro 经 `hamir reproduce`) |

### M3(MIR + Passes)

| # | 声明 | 复核方式 |
|---|---|---|
| M3-1 | MIR 三类节点从 bound terms 构建,构造顺序不敏感 | `tests/unit/test_passes.py::test_mir_structure` / `test_mir_stable_under_construction_order` |
| M3-2 | 每 pass 输出计划 §3 要求的完整 provenance 块 | `evidence/m3/pass_provenance.json`;`PassResult.provenance()` 字段断言 |
| M3-3 | **故意破坏物理的 pass 被数值验证门拒绝**(不是被静默应用) | `test_pass_rejects_silent_numeric_change`:翻 bond_k 符号的 CorruptingPass → refused "MISMATCH" |
| M3-4 | 安全 pass 集合在 M0 语法上可证安全(仅规范化/零测项删除) | `passes/safe.py` 文档串 + `test_passes_preserve_physics_bitwise`(逐位相等) |

### M4(JAX)

| # | 声明 | 复核方式 |
|---|---|---|
| M4-1 | parity ~1e-15(10 用例) | `evidence/m4/jax_parity_report.json`(阈值 1e-9,实测 1.3e-15/1.1e-15);`tests/cross_backend/test_jax_parity.py` |
| M4-2 | **autograd 力 = 显式散布力**(~1e-16) | `test_jax_autograd_matches_explicit_forces`;`evidence/m4/` autograd 行 |
| M4-3 | JIT 与非 JIT 一致 | `test_jax_jit_matches_non_jit` |
| M4-4 | float64 强制 | `backends/jax/adapter.py` import 时 `jax_enable_x64`;demo 上能量 bitwise 相等 |

### WP6(profiler/benchmark)

| # | 声明 | 复核方式 |
|---|---|---|
| W6-1 | 逐项耗时映射 MIR 节点 | `runtime/profiler.py`;smoke 输出 bonds/lj/coul 各 ~0.06–0.08 ms |
| W6-2 | benchmark 遵守公平协议(同 IR 同坐标、warmup 剔除、中位数+IQR) | `benchmarks/run_benchmarks.py`;输出明示"NO performance claims"(计划规则 9) |

---

## 2. 审计员应重点怀疑的地方(自我暴露)

1. **parity 阈值是我校准的**:`m1/m4` 的 threshold 由我选(实测值 + 余量),不是独立方指定。复核时建议自己重算残差分布而不只看 pass/fail。
2. **fuzzer 的"100 种子全过"**:覆盖的是生成器能生成的空间(M0 语法内、粒子 ≤12、距离 ≥0.22nm)。它没覆盖:singularity 邻域、超大参数、三斜盒外的退化输入。发现率 0 的部分原因是搜索空间保守。
3. **缺陷库的"4/4"**:4 个 future 类(1-4 scaling、PME 冲突、λ 缓存误用、量级错误)是**声明不检测**,不是检测通过。其中"Å 数值当 nm"这类量级错误在本架构下**原理上就抓不到**,需要物理合理性启发式(未实现)。
4. **λ 语义窄**:端点锁定 [0,1]、线性插值、单 λ。softcore、多 λ、λ 依赖拓扑全部拒绝(HI-CAP-002 等)。
5. **OpenMM 适配器规模**:每对一条 bond,O(N²);邻居表/interaction group 未做(M5)。
6. **M3 的 pass 集合极保守**(3 个规范化类 pass):kernel fusion、邻居共享、λ 缓存等**有意不做**,错误模型未建立。这不违反计划——计划明确 M2/M3 Gate 未过不得写 CUDA/fusion。
7. **benchmark 数字无意义**:n≤16 的体系上 OpenMM/JAX 的固定开销主导;这些数字只证明测量管线工作,引用任何"谁快谁慢"都违规。
8. **jigsaw 风险**:测试通过 `tests/helpers.py` 的共享生成器;它若出错,fuzzer/缺陷库/随机 parity 会同错。缓解:corpus 有独立手算 oracle;helpers 生成器没有独立 oracle —— 这是已知缺口。
9. **JAX 环境**:jaxlib 0.10.2 + jax-cpu;x64 在模块 import 时强制。CUDA 插件版本不匹配的告警在登录节点无影响(GPU 本就不可用)。

## 3. 已知未实现(计划内边界,非遗漏)

- LIR / kernel fusion / CUDA / autotuner(M5+;计划明令 M2/M3 Gate 未过禁写);
- 积分器、恒温器、轨迹、系综检验(完全未做——M0–M4 是单点能量/力/λ);
- PME、cutoff、1-4 scaling、softcore、混合规则、三斜盒;
- MIR 无独立执行引擎(声明图 + 指纹,执行仍由三后端各自承担);
- ML/MM / ABFE / QM/MM 适配器(计划 WP7,M6+);
- 无 LICENSE 文件(等你定);`pyproject.toml` license 字段为 TBD。

## 4. 仓库地图(审计导航)

```text
docs/               CONSTRUCTION_PLAN(施工文档+日志) · semantics(语义契约)
                    · architecture · RESEARCH_AND_IMPLEMENTATION_PLAN(原始计划) · adr/
schemas/            physical-ir-v0.json(生成物,勿手改)
src/hamiltonianir/
  errors.py         全部错误码
  hir/              schema.py(权威)· loader.py · core.py(canonical 顺序)
  units/            pint 边界 + 规范单位制
  operators/        3 算子契约
  backends/numpy_ref/   kernels.py(参考)· interpreter.py · report.py
  backends/openmm/  adapter.py(ADR-002)
  backends/jax/     adapter.py(x64 强制)
  mir/graph.py      计算图
  passes/           framework.py(三道门)· safe.py(3 安全 pass)
  validation/       base/registry/rules/report · inject.py
                    · fuzzing/{generator,defects}.py · reducer/delta.py
  runtime/          env.py(指纹)· positions.py · profiler.py
  cli/main.py       hamir 五命令
tests/              unit/ · properties/ · cross_backend/{openmm,jax} ·
                    defect_injection/ · corpus/(含独立 naive oracle)
tolerance_policies/ force_fd_v1 · m1_parity_v1 · m4_parity_v1(阈值+实测)
evidence/           m0/ m1/ m2/ m3/ m4/ summary.json(哈希锚定)
benchmarks/         run_benchmarks.py + results/latest.json
scripts/            export_schema · env_fingerprint · make_m0_evidence ·
                    make_m1_m4_evidence
```

## 5. 审计建议顺序

1. 跑 §0 的五条命令确认基线(2 分钟);
2. 抽查 M0-4 的手算 golden 值(拿计算器核 2–3 个);
3. 读 ADR-002,自己跑一遍跨界 pair 探针脚本验证 OpenMM 行为;
4. 审 `tolerance_policies/` 三个文件:阈值 vs 实测余量是否合理;
5. 读 §2 的九条自我暴露,决定哪些需要补独立验证;
6. 若要提交 git:整个仓库是干净状态,由你决定 init/commit 策略(我未做任何 git 操作)。

## 6. 基础设施补强批次(2026-10-26,用户点名六项全部建成)

| # | 交付 | 声明强度 | 证据 / 复核 |
|---|---|---|---|
| I1 | **MIR 独立执行引擎** `mir/execute.py`:图直接可执行,不触碰 HIR 对象 | 图完整性(执行结果与解释器位级相等);*注明*:kernel 与参考共享,验的是"图是完整可执行描述",非物理独立 | `evidence/infra/mir_execution.json`;`tests/unit/test_infrastructure.py` |
| I2 | **JAX 持久编译缓存** `backends/jax/cache.py`:key=IR指纹+pass配置+jax版本+环境指纹+形状+float64(§8.1);`evaluate_jit` 经 autograd 出力;λ 为 traced 参数(同编译多 λ 值复用) | key 落盘、命中计数、进程内复用真实;AOT artifact 序列化**依赖 flatbuffers(环境只读装不了),运行时探测、如实记 false**,跨进程命中记 `key_hit_recompiled` | `evidence/infra/jax_cache_report.json`;`test_cache_hit_and_persistence` |
| I3 | **Autotuner** `runtime/autotuner.py`:默认空间 {numpy_ref, openmm/{CPU,Reference}, jax/{eager,jit}};候选**先过正确性门**(autotune_gate_v1)再计时;全拒→无条件回退 numpy_ref;决策按 §8.1 式 key 落盘 `cache/autotune/` | 破坏性候选被门拒绝(测试注入翻倍能量的假后端);同条件决策复现(缓存命中);timing 属测量不入证据 | `evidence/infra/autotuner_report.json`;`test_autotuner_*` |
| I4 | **多设备接口** `backends/devices.py`:设备枚举、DevicePlan、SingleDevicePlacement(可用)、MultiDevicePlacement(**拒绝** HI-CAP-005,partitioning 需 M5 误差模型);JAXBackend 加 device 参数 | 接口真实存在;多设备**拒绝而非假装支持** | `test_multi_device_placement_refuses_with_hi_cap_005`;`docs/semantics.md` §5 HI-CAP-005 |
| I5 | **独立 oracle** `tests/oracle.py`:零包内 import,按名走 dict、标量双循环、自带 min-image 与 FD;锚定共享生成器 + fuzzer 输出(能量逐项 + FD 力) | 关闭 §2 第 8 条缺口(同源同错风险) | `evidence/infra/oracle_crosscheck.json`;`tests/properties/test_oracle_crosscheck.py` |
| I6 | **OpenMM Reference 平台 parity**:全 parity 矩阵在所有可用平台跑 | 关闭 §2 平台漂移缺口 | `tests/cross_backend/test_openmm_platforms.py`(本机 CPU+Reference 双过) |
| I7 | **三篇文档** developer-guide / testing-and-evidence / benchmarks | 内容与实现一致 | `docs/` |
| I8 | **CI** `.github/workflows/ci.yml`:pytest 全量 + schema 防漂移 + M0 证据确定性 + 环境指纹确定性;JAX 强制 CPU | 文件就绪;**未本地执行过**(无 git),仓库建立后生效——文件头注释已声明 | 文件本体 |

施工期修复的 cache.py 真 bug(审计可查):autotuner 先编译同一体系后,报告阶段的进程缓存命中会在磁盘 entry 缺失时写出只含 `process_hits` 的**裸 entry**(元数据丢失)。已修:进程命中遇磁盘缺失时重建完整元数据(`recovered_process_hit: true`)。

## 7. 审计建议顺序(更新)

1. 跑 §0 的六条命令确认基线(2 分钟);
2. 抽查 M0-4 的手算 golden 值(拿计算器核 2–3 个);
3. 读 ADR-002,自己跑一遍跨界 pair 探针脚本验证 OpenMM 行为;
4. 审 `tolerance_policies/` 四个文件:阈值 vs 实测余量是否合理;
5. 核对 §2 自我暴露:I5/I6 已关闭第 8 条(共享生成器)与平台缺口,其余照旧;
6. 若要提交 git:整个仓库是干净状态,由你决定 init/commit 策略(我未做任何 git 操作)。
