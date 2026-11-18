# ADR-005: 导入 OpenMM System 作为宿主体系（v0.1：真空 / NoCutoff 的标准 Amber 项）

状态:**已接受**(2026-11-16,用户原话:"可以 做起来试试";接受范围含"用 S4 当第一个真实体系"与"复制约 2.2 MB 测试数据进本仓库")· 影响:`docs/PROJECT_DESIGN.md` §10 R1 的前置条件 · 扩张原生物理范围(按 PROJECT_DESIGN §1:先 ADR,再实现和验证)

## 背景

R1 要求"一个真实算法的参考闭环"。真实算法都运行在带完整力场的真实体系上,而当前 HIR 只能表达:谐振键、无截断 LJ、直接库仑,每个项只带**一组全局参数**,跑过的体系最多十几个粒子。没有宿主体系,真实插件就没有地方接,也无法和原生项逐项对照。

首个真实测试体系提议用 JAXPBSA 固定好的 S4 产物(只读引用,不改对方仓库)。2026-11-16 对 `/home/ruigengji/JAXPBSA/data/prepared/S4_system.xml` 的只读检查:

| 项 | 内容 |
|---|---|
| 规模 | 1835 原子(受体 1655 + 配体 180,`S4_meta.json`) |
| 力 | HarmonicBondForce、HarmonicAngleForce、PeriodicTorsionForce、NonbondedForce 各 1 个,没有别的力 |
| 非键 | `method="0"`(NoCutoff,真空),10016 条 exception |
| 键合条目 | 谐振键 949 条、角 3337 条、二面角 6270 条 |
| 约束 | 907 条(应为 X–H 键;这些键不在 HarmonicBondForce 里,所以导入后的单点能与 OpenMM 一致);没有虚拟位点 |
| 固定校验 | `S4_meta.json` 记录 `system_sha256` 与 `canonical_sha256` |

所以 v0.1 不需要 PME、cutoff 或周期边界。

## 决策(提议)

1. **范围只到 S4 需要的部分。** 支持 HarmonicBondForce、HarmonicAngleForce、PeriodicTorsionForce,以及 `method=NoCutoff` 的 NonbondedForce(含 exceptions)。CMMotionRemover 没有能量,记录后忽略。约束记录下来但不参与能量。其他任何 Force、非 NoCutoff 的 NonbondedForce、虚拟位点,一律在导入时拒绝,不近似、不跳过。
2. **新增逐项参数表算子,不改现有算子。** 现有 `harmonic_bond`/`lennard_jones`/`coulomb_direct` 的语义和测试保持不变。新增四个算子,参数按条目给出(每根键、每个角、每个二面角各一行,每个原子各一组 q/σ/ε):
   - `harmonic_bond_table`:`U = Σ ½ k_b (r − r0_b)²`
   - `harmonic_angle_table`:`U = Σ ½ k_a (θ − θ0_a)²`
   - `periodic_torsion_table`:`U = Σ k_t [1 + cos(n_t φ − φ0_t)]`
   - `nonbonded_lb_nocutoff`:所有原子对用 Lorentz–Berthelot 组合规则(σ_ij = (σ_i+σ_j)/2,ε_ij = √(ε_i ε_j))算 LJ + 库仑;exception 表里的原子对改用表里给的 chargeProd/σ/ε(含全零的排除对),不再用组合规则。
3. **公式照抄 OpenMM,包括 ½ 因子。** 新算子的 `expression` 与 OpenMM 文档一致,导入时不做任何因子换算。现有 `harmonic_bond` 是 `k (r − r0)²`,与新算子差一个 ½,两者是不同的算子,文档里并列写明,避免混用。
4. **表示方式:schema 升到 v0.2。** 新增"逐项参数表"这种参数形态:每列有名字和单位,行数等于条目数;粒子表增加可选的 σ、ε。这是对 schema 的扩展,v0.1 文档仍然合法。具体字段名在实现时定,改动后同步 `schemas/physical-ir-v0.json` 的导出和防漂移检查。
5. **单位。** OpenMM XML 本身就是 nm、kJ/mol、e、rad,与本项目规范单位一致,导入时只做核对,不换算。
6. **λ。** v0.1 导入的项不带 λ。
7. **后端。**
   - NumPy 参考后端:实现全部四个新算子,作为参照。
   - OpenMM 后端:新算子映射回 OpenMM 的原生 Force(不是逐对 CustomBondForce,1835 原子有约 168 万对,逐对写不下),按精度策略比较:Reference/CPU 用 float64,CUDA/OpenCL 用 mixed。
   - JAX 后端:v0.1 拒绝(HI-CAP-004)。
8. **拒绝的错误码。** 优先复用 HI-CAP-001(算子或特性超出支持集合),context 写明是哪种 Force 或哪个设置。如果复用不够区分,再按 append-only 规则新增 HI-IMP-* 并同步更新 `semantics.md` §5。

## 验证计划(实现后、宣称完成前必须全部做完)

1. **逐项对照 OpenMM Reference(float64)。** 在 S4 的规范坐标和若干扰动几何上,逐个 Force 比较能量和力。阈值按 ADR-003 实测校准后写进新的 tolerance policy,不预先拍定。
2. **库仑常数先核对。** 本项目用 138.935456;要实测 OpenMM 8.5.2 实际用的常数。如果不同,先决定以谁为准、写进文档,再设阈值,不能用放宽阈值掩盖常数差。
3. **独立 oracle。** 按 `tests/oracle.py` 的做法,用纯标量循环、零包内 import,独立实现角度、二面角和 exception;在原子子集上对照。
4. **有限差分验力。** 在随机抽取的原子子集上做 F = −∇U 检查。全体系 5505 个坐标逐一做 FD 太慢,不做。
5. **缺陷注入,必须被检出。** 漏掉 exception(忘了 1-4 缩放)、键常数差 2 倍、二面角相位取反。
6. **拒绝路径测试。** PME 体系、带 CustomForce 的体系、带虚拟位点的体系都必须被拒绝,并返回正确的错误码。

## 测试数据

把 `S4_system.xml`(约 2.0 MB)和 `S4_complex.cif`(约 0.24 MB)复制到本仓库 `tests/corpus/external/jaxpbsa_s4/`,一共约 2.2 MB。复制后用 `S4_meta.json` 记录的 sha256 核对,并在同目录写来源说明。对方仓库只读,不改。

## v0.1 明确不做

PME、cutoff、switching、色散校正、周期边界;GB/隐式溶剂;CMAP;Custom*Force;虚拟位点;Drude/极化;导入项的 λ;JAX 后端;任何插件相关的接入(R1 的插件部分另起 ADR)。

## 后果

- schema 升到 v0.2(向后兼容),新增四个算子,NumPy 和 OpenMM 两个后端各加一条路径;
- R1 有了真实宿主体系,可以接第一个真实插件;
- 1835 原子的 NumPy 全对求和单次求值较慢(约 168 万对),验证用例的规模按实测耗时安排;
- 待用户确认:用 S4 当第一个真实体系;把约 2.2 MB 测试数据复制进本仓库。

## 实施记录（2026-11-16）

已实现：
- schema 0.2：粒子的 `lj_sigma`/`lj_epsilon`，项的 `table`，选择类型 `table_entries`；加载器接受 0.1 和 0.2。`schemas/physical-ir-v0.json` 已重新导出，防漂移检查通过。
- 算子 `operators/table.py`；NumPy 内核 `backends/numpy_ref/table_kernels.py`；导入器 `importers/openmm_system.py`。
- MIR 新增 `TableKernelNode`，导出时带参数表摘要；`system_fingerprint` 升到 v3，覆盖逐原子 σ/ε；`DeadTermEliminationPass` 不会删除表项。
- OpenMM 后端把四个表算子映射回原生 Force（第 7 条）。

验证（全部实跑，kasuga01，openmm 8.5.2）：
- S4 规范几何 + 4 个扰动几何、10 个随机相位的合成体系，逐力对照 OpenMM Reference：能量最大 1.03e-13，力最大 6.6e-15；FD 最大 1.6e-9。见 `experiments/2026-11-16_adr005_import/`。容差写入 `tolerance_policies/import_parity_v1.json`（1e-10）。
- 测试 `tests/cross_backend/test_openmm_import.py`，25 条：验证计划 1–6 全部覆盖，外加 schema、指纹、MIR、pass、后端。全套 244 passed。

和提议不同、或提议时不知道的地方：
1. **库仑常数**：OpenMM 8.5.2 实际用 138.93545764438198（CODATA-2018），本项目 `coulomb_direct` 用 138.935456，相对差 1.2e-8。按决策第 2 条之外的处理：导入的非键项把 k_e 作为**显式声明的标量参数**，取源引擎的值；现有算子的常数不动。OpenMM 后端遇到声明值和本机不一致时拒绝（HI-CAP-003）。**用户决定（2026-11-16）**：现有常数"这个一定要改"。全项目已改为 138.93545764438198（`operators/coulomb.py`；测试里独立写出常数的 oracle、corpus、插件测试同步更新；金标准值随之更新）；m0–m4 与 infra 证据已重建（旧版备份在 `evidence/archive-2026-11-10/`，日志在 `experiments/2026-11-16_adr005_import/evidence_rebuild/`），全套 244 passed。
2. **CPU 平台精度**：实测 OpenMM CPU 的原生 NonbondedForce 不是 float64（S4 非键能量相对差 5.6e-7、力 1.9e-5），原生键合项是（~1e-15）。CPU 后端含非键表项时声明 `mixed`。11-02 把 CPU 列为 float64 平台，只对旧的逐对 CustomBondForce 路径成立。用户确认（2026-11-16）："对的 他是mix"。
3. **大体系 mixed 容差**：CUDA/OpenCL 在 S4 上，键的力残差到 2.1e-4，超出只在 n ≤ 16 上标定的 `m1_parity_mixed_v1`（力 2e-4）。大体系 mixed 容差**待用户同意后再标定**；在此之前，测试不对 S4 上的 mixed 后端做数值断言。
