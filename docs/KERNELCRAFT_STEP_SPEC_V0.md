# KERNELCRAFT step spec v0 数据规范

> 上游:RFC §13(DSL 示意,**非**已定 API);架构 01 §0–§1(L0 落地范围);
> 语义 02 §1–§3(语义对象与效应模型);施工 03 §3 批次 0。本文是批次 0 的
> 产物设计:schema、字段表、内建算子清单(含钉死的数学形式)、完整示例、
> 校验规则与负向用例集。词汇一律对齐 MOLINK(套件索引 §3)。
>
> 状态:已实现(批次 0 起,2026-11-12/13);§7 SS 决定已由用户确认(ADR 2026-11-12)。
> 验收见 `docs/archive/docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`。

## 0. 定位与表示

- step spec 是 V0 的**唯一输入形态**:一份机器可校验的 JSON,描述一个可
  编译的 MD step——体系与拓扑、初始状态引用、L0 contract 块、算子清单
  (力/CV/观测)、积分器、执行与验证要求。
- **双表示,单一规范形态**(SS-1):规范形态是 JSON,schema 文件
  `schemas/kernelcraft/step-spec-v0.schema.json` 是唯一校验对象;YAML 只作
  人写前端,加载后先转 JSON 再过 schema,避免两份 schema 漂移。
- **版本**:顶层 `schema_version`,V0 恒为 `"0"`;破坏性字段变更 bump 并在
  本文件记变更表(01 §7)。
- **身份**:跨运行对齐靠 `run_id` 字符串 + 单调 epoch,spec 不携带、不计算
  自身 hash(D-5;契约 v0.2 §2)。
- **精简原则**:用户只写"物理与接线"(算子 type、参数、epoch 接线);其余
  (状态 buffer 目录、force zero、积分四阶段、能量 scratch)由前端
  **elaboration**(批次 1 的首个 pass,06 §2.0)确定性推导生成,详见 §2。

## 1. 顶层结构与字段表

```text
{
  schema_version : "0"
  run_identity   : { run_id }
  system         : { n_particles, pbc, box?, topology, masses, initial_state }
  contract       : { units, precision, operators_declared }      # L0 内联
  operators      : [ OperatorSpec, … ]                           # §3 内建清单
  integrator     : { type: velocity_verlet, dt_ps }
  execution      : { trace{…}, determinism_level }               # stream/边界固定
  validation     : { oracle[], nve_steps, tolerance_policy, compare_intermediates }
}
```

| 字段 | 类型 | 必填 | 约束 | 语义 | 出处 |
|---|---|---|---|---|---|
| `schema_version` | string | ✓ | 恒 `"0"` | schema 版本 | 01 §7 |
| `run_identity.run_id` | string | ✓ | 非空 | 运行身份;进入 IR/trace/报告 meta | D-5 |
| `system.n_particles` | int | ✓ | >0 | 粒子数 N;所有 per-particle buffer 的形状来源 | 02 §1 |
| `system.pbc` | bool | ✓ | — | 周期边界开关(V0 仅正交盒) | 04 §2.2 |
| `system.box` | [a,b,c] | pbc=true | 每个 >0,nm | 正交盒边长;PBC 时 cutoff 校验用它(P106) | 02 §1 |
| `system.topology.bonds` | [[i,j],…] | ✓ | 0≤i,j<N,i≠j | 键合对(显式给,V0 不解析力场文件);同时是 LJ 的 1-2 排除集(SS-6) | 05 §3 |
| `system.topology.exclusions` | string | ✓ | 恒 `"1-2"` | V0 固定;其他排除阶预留 | SS-6 |
| `system.masses.file` | string | ✓ | .npy,float64,[N] | 质量,单位 u | 02 §1 |
| `system.initial_state.file` | string | ✓ | .npz,float64 | 含 `positions[N,3]`、`velocities[N,3]`,nm、nm/ps;epoch 记 t=0 | 02 §2 |
| `contract.units` | object | ✓ | 恒 `{length: nm, energy: kJ/mol, time: ps}` | V0 唯一允许的单位系;出现其他值即 P105 | 02 §5 |
| `contract.precision.policy` | string | ✓ | `float64` \| `mixed` | 执行轨道精度;V0 首版仅 `float64` 生效(P110) | 02 §5.1 |
| `contract.operators_declared` | [string] | ✓ | 与 `operators[].name` 集合相等 | L0 算子清单声明;不一致即 P109 | 01 §1 |
| `operators[]` | array | ✓ | 见 §3 | 算子清单;顺序即 IR 算子表序(节点 id、tie-break、能量求和序都源于它) | 06 §0 |
| `integrator.type` | string | ✓ | 恒 `velocity_verlet` | V0 唯一积分器;由前端展开为四个 vv 算子(SS-3),**用户不手写积分阶段** | RFC §7.1 |
| `integrator.dt_ps` | number | ✓ | >0 | 步长,ps | RFC §7.1 |
| `execution.trace.*` | bool | ✓ | — | `dot`/`json_ir`/`timeline`/`buffer_lifetimes`/`write_counts` 五个开关(03 批次 4) | RFC V0 必须实现 |
| `execution.determinism_level` | string | ✓ | 恒 `run_to_run` | V0 固定;不宣称 bitwise(02 §5.5) | 02 §5 |
| `validation.oracle[]` | [string] | ✓ | 子集 of `cpu_fp64`,`openmm_aligned` | 启用的 oracle 轨道(04 §2) | 04 §2 |
| `validation.nve_steps` | int | ✓ | >0 | NVE 漂移统计的步数 | 04 §1 |
| `validation.tolerance_policy` | {path,version} | ✓ | 文件存在 | 容差策略文件引用;报告引用版本号,不内嵌裸数字 | 04 §2.3 |
| `validation.compare_intermediates` | bool | ✓ | 恒 `true` | 逐算子中间量对照(身份变换对照纪律) | 02 §5.3 |

V0 固定、不在 schema 中出现(出现即 P002):`stream`(恒单 stream)、
`sync_boundary`(恒 per_step)、多 execution 策略——这些是 01 §3 的执行模型
常量,留给 V1 的开关位。

## 2. epoch 表达式与 elaboration 分工

**epoch 字段语法**(算子 view 是分离字段:`buffer` / `epoch` / `mode`;
实例记法 `<buffer>@<epoch>` 用于 IR、文档与诊断):

- view 的 `epoch` 字段仅允许 `"t"`、`"t+1"`;其余取值(`"t-1"`、实例记法
  误入、空值)一律 P104(V0 不用更大偏移)。
- 读一个本计划内无人产生的**实例**(buffer+epoch 组合)= **计划携带输入**
  (carried-in):V0 合法集恰为 `positions@t`、`forces@t`(上一 step 尾部
  `vv_x`/力块产物;boot step 0 由初始状态与执行器前置力块供给,06 §2.7)。
  `forces@t` 的携带合法性由 R-06 溯源判定(02 §2 规则 5);其余未定义读由
  R-01 拒。
- 引用必须显式:`buffer` 与 `epoch` 两字段都必填,缺省由 P0(P001)报。

**elaboration 分工**(批次 0 只做 spec 层;批次 1 的 Elaborate pass 做展开,
细则在 06 §2.0):

| 项 | 谁负责 | 结果 |
|---|---|---|
| 状态 buffer 目录(positions/velocities/forces/box) | 前端按 `system` 推导 | BufferSpec,带 lifetime_class |
| `force_zero` 算子 | 前端在首个力累积前自动插入(SS-4) | `elaborated: true` 的算子节点 |
| vv 四算子(`vv_v_half`/`vv_x`/`vv_f`/`vv_v_half2`) | 前端按 `integrator` 展开(SS-3) | 同上;epoch 接线固定,见 §3 |
| `energy_partial_op<k>` scratch | 前端为每个产力算子生成(SS-5) | temporary_stage buffer + 归约节点 |
| 观测 record buffer(`cv_value`/`rmsd`/`energy_total`) | 前端按 observer 算子生成 | host_visible_output,批量拷回 |
| `kinetic_energy` 观测(2026-11-13 加,用户:"可以 加进IR 看看") | 前端恒插入(读 `velocities@t+1`,质量隐式) | record `kinetic_energy@t+1`(kJ/mol),与 `energy_total@t+1` 同一时刻,供 NVE 总能量 H = K + U |

**分工纪律**:elaboration 只增不改——用户写的算子 id 与顺序保持;一切
生成物带 `elaborated: true`,trace/DOT 可见(RFC §14 可解释性)。Verifier
对 elaboration 产物同样全量检查(SS-4 的 zero 由前端保证 ≠ 免检,R-03 独立
复查)。

## 3. 内建算子清单(V0 全集)

`type` 是封闭集合;spec 引用清单外的 type 即 P101。每个内建 type 的
**效应、单位、accumulation、合法 view 接线**由算子注册表
(`api/operators_registry`)唯一给出(SS-2),spec 写错接线即 P115。
`kind` 取值:`force_provider` | `observer`;`integrate` 仅前端生成
(SS-3;spec 出现即 P115)。

| type | kind | domain | params(单位) | 接线(inputs → outputs) | 备注 |
|---|---|---|---|---|---|
| `force_zero` | force_provider | Global | 无 | → `forces@t` mode=zero | **仅前端生成**(SS-4) |
| `harmonic_bond` | force_provider | PerBond | `k`(kJ/mol/nm²)、`r0`(nm),标量,全体键共用 | `positions@t` → `forces@t` atomic_add;`energy_partial_op<k>@t` reduce | 键集 = `topology.bonds` |
| `lj_cutoff` | force_provider | PerPair | `epsilon`(kJ/mol)、`sigma`(nm)、`cutoff`(nm),标量 | 同上 | O(N²) 全对 − 1-2 排除;PBC 最小镜像 |
| `cv_distance_bias` | force_provider | PerPair(单对) | `i`、`j`(原子号)、`k`(kJ/mol/nm²)、`d0`(nm) | `positions@t` → `forces@t` atomic_add(两原子);energy scratch;record `cv_value@t` | bias 含解析梯度 |
| `cv_contact_bias` | force_provider | PerPair(A×B 组) | `group_a`、`group_b`(索引表)、`r0`(nm)、`p`(偶数,默认 6)、`k`、`c0` | 同上 | smooth switching,见公式 |
| `rmsd_observer` | observer | Global | `group`(索引表)、`ref_file`(.npy) | `positions@t` → record `rmsd@t`;**无任何写** | 全局归约边界;V0 观测不施 bias(04 §4 C3) |
| `kinetic_energy` | observer | Global | 无 | `velocities@t+1` → record `kinetic_energy@t+1` | **仅前端生成**(2026-11-13);K = ½ Σ m_i \|v_i\|²,u·(nm/ps)² = kJ/mol |

**钉死的数学形式**(CPU oracle 与 CUDA kernel 都必须逐字实现;偏差 = 缺陷):

```text
harmonic_bond :  U(r)  = ½·k·(r − r0)²
                 F_i   = −k·(r − r0)·r̂   (作用于键两端,反号)
                 r 为 PBC 最小镜像距离(pbc=true 时)

lj_cutoff     :  U(r)  = 4ε·[(σ/r)¹² − (σ/r)⁶]      (r < cutoff,否则 0)
                 F(r)  = (24ε/r)·[2(σ/r)¹² − (σ/r)⁶]·r̂
                 plain truncation:无 shift、无 tail correction(SS-6);
                 排除 1-2 键合对

cv_distance   :  d    = |x_i − x_j|(PBC 最小镜像)
                 U    = ½·k·(d − d0)²
                 ∂U/∂x_i = k·(d − d0)·d̂,x_j 取反号

cv_contact    :  s(r) = 1 / (1 + (r/r0)^p)          (p 偶数)
                 C    = Σ_{a∈A, b∈B} s(r_ab)         (PBC 最小镜像)
                 U    = ½·k·(C − c0)²
                 ∂U/∂x_a = k·(C − c0)·Σ_b s'(r_ab)·∇_a r_ab,力 F_a = −∂U/∂x_a
                 (2026-11-13 验收 D7 更正:原式多一个负号,写成了力)
                 record cv_value = C,无量纲(验收 D6)
                 s'(r) = −p·r^(p−1)·r0^p / (r^p + r0^p)²

rmsd_observer :  Kabsch:去质心 → 协方差 → SVD → 最优旋转 → RMSD;
                 仅输出残差,不产力(R-09:observer 无写)
```

**VV 四算子的固定接线**(前端生成,展示在此供审):

```text
vv_v_half  : velocities@t , forces@t      → velocities_half@t  (v += dt/2·M⁻¹F)
vv_x       : positions@t  , velocities_half@t → positions@t+1
力块(落位) : zero(forces@t+1);用户力类算子落位:positions@t+1 → forces@t+1
             (atomic_add)+ 各自 energy partial 与 record buffer
vv_v_half2 : velocities_half@t , forces@t+1 → velocities@t+1   (v += dt/2·M⁻¹F)
```

注:`positions@t`/`forces@t` 是**计划携带输入**(上一 step 尾部产物,
05 §2);每 step 恰一次力评估(= 力块),boot step 0 的初始力块由执行器
前置(06 §2.7)。**落位规则**(2026-11-12 施工定稿,06 §2.0):用户力类
算子在 spec 里按抽象落位书写(读 `positions@t`、写 `forces@t`),elaboration
统一落位到力块(t+1)——其结果即下一 step 的携带输入 `forces@t`(R-06
溯源);observer 保持声明落位(t)。V0 因此**没有独立的 `vv_f` 算子**:力
评估段 = force_zero + 用户算子落位(RFC §7.1 中步形式)。spec 写单步通用
形态,复用链合法性由 R-06 静态判定(SS-7)。

## 4. 完整示例(C1 配置,04 §4)

```json
{
  "schema_version": "0",
  "run_identity": { "run_id": "kc-v0-c1-001" },
  "system": {
    "n_particles": 1024,
    "pbc": true,
    "box": [3.912, 3.912, 3.912],
    "topology": { "bonds": [[0, 1], [1, 2], "…(截断)"], "exclusions": "1-2" },
    "masses": { "file": "masses.npy" },
    "initial_state": { "file": "state_step0.npz" }
  },
  "contract": {
    "units": { "length": "nm", "energy": "kJ/mol", "time": "ps" },
    "precision": { "policy": "float64" },
    "operators_declared": ["bond", "lj", "cv_d"]
  },
  "operators": [
    { "name": "bond", "type": "harmonic_bond", "kind": "force_provider",
      "params": { "k": 2500.0, "r0": 0.152 },
      "inputs":  [{ "buffer": "positions", "epoch": "t" }],
      "outputs": [{ "buffer": "forces", "epoch": "t", "mode": "atomic_add" }] },
    { "name": "lj", "type": "lj_cutoff", "kind": "force_provider",
      "params": { "epsilon": 0.35, "sigma": 0.32, "cutoff": 0.9 },
      "inputs":  [{ "buffer": "positions", "epoch": "t" }],
      "outputs": [{ "buffer": "forces", "epoch": "t", "mode": "atomic_add" }] },
    { "name": "cv_d", "type": "cv_distance_bias", "kind": "force_provider",
      "params": { "i": 42, "j": 78, "k": 100.0, "d0": 0.40 },
      "inputs":  [{ "buffer": "positions", "epoch": "t" }],
      "outputs": [{ "buffer": "forces", "epoch": "t", "mode": "atomic_add" }] }
  ],
  "integrator": { "type": "velocity_verlet", "dt_ps": 0.002 },
  "execution": {
    "trace": { "dot": true, "json_ir": true, "timeline": true,
               "buffer_lifetimes": true, "write_counts": true },
    "determinism_level": "run_to_run"
  },
  "validation": {
    "oracle": ["cpu_fp64", "openmm_aligned"],
    "nve_steps": 1000,
    "tolerance_policy": { "path": "tolerance/kernelcraft-v0/base.json",
                          "version": "0.1.0" },
    "compare_intermediates": true
  }
}
```

C2/C3 示例在批次 3(CV kernel)落地时补入 `examples/`, schema 不变。

## 5. 校验与诊断(批次 0 验收判据)

三层分工:**P0(schema 语法)→ P1(前端语义)→ E(Verifier,02 §4,批次 2)**。
诊断对象统一(RFC §14 可解释性):

```json
{ "code": "KC-P107", "severity": "error",
  "pointer": "/operators/1/params/cutoff",
  "message": "cutoff 0.9 nm 超过盒半边长 1.956/2…(实际文案按模板)",
  "ref": "SS-6 / PBC 纪律" }
```

### 5.1 诊断码表

| 码 | 层 | 条件 |
|---|---|---|
| KC-P001 | P0 | 缺必填字段 |
| KC-P002 | P0 | 未知字段(含 §1 末列的固定项;未知语义不静默接受,沿 F4 精神) |
| KC-P003 | P0 | 字段类型/形状不符 schema |
| KC-P004 | P0 | JSON 语法错误 |
| KC-P005 | P0 | YAML→JSON 转换失败 |
| KC-P101 | P1 | 未知算子 type(不在 §3 清单) |
| KC-P102 | P1 | 算子 `name` 重复 |
| KC-P103 | P1 | epoch 引用解析失败:buffer 名不存在;或读 `@t` 无产生方且不属携带输入合法集(`positions@t`/`forces@t`);或读 `@t+1` 无产生方 |
| KC-P104 | P1 | epoch 字段非法(仅允许 `t`/`t+1`;如 `t-1`、实例记法误入) |
| KC-P105 | P1 | 单位不在允许集(02 §5:绝不混用) |
| KC-P106 | P1 | params 越域(k≤0、p 非偶数、cutoff≤0、dt_ps≤0、`cv_distance_bias` 的 i==j…) |
| KC-P107 | P1 | PBC 下 cutoff > 盒半边长 |
| KC-P108 | P1 | 原子索引越界/重复;组索引表为空 |
| KC-P109 | P1 | `operators_declared` 与 `operators` 不一致 |
| KC-P110 | P1 | `precision.policy: mixed`——V0 首版未启用(启用后此码删除) |
| KC-P111 | P1 | `integrator.type` 非 `velocity_verlet` |
| KC-P112 | P1 | 用户 spec 中出现 `integrate` kind 或手写 vv/force_zero 算子(SS-3/SS-4) |
| KC-P113 | P1 | 外部文件缺失/不可读/形状 dtype 不符(masses、state、组索引、ref) |
| KC-P114 | P1 | 引用了推导目录之外的 buffer 名 |
| KC-P115 | P1 | view 接线/ kind 与注册表模板不符(SS-2) |

### 5.2 负向用例目录(批次 0 验收 = 下表全绿)

每码至少一例;用例 = 输入变异描述 + 期望码,落
`tests/frontend/test_spec_negative.py`,体例沿本仓负向测试纪律(D-7 的
spec 层对应物)。P0 层每码一例;P1 层每码一例,另加三例组合:P107×P106
同报、P104 与 P103 的判别(先语法后引用)、P109 双向(多报/漏报)。

## 6. 与 MOLINK 契约的映射概表

step spec 是 step 内、单编译单元的输入;V1+ 从 module manifest 导出时按
下表对齐(细则在 06 §4):

| spec 字段 | 契约 v0.2 / ARCH §6.2 对应 | 备注 |
|---|---|---|
| `contract` | Module Contract `physics`(单位、力语义) | V0 内联;V1 由 manifest 导入 |
| `operators[].kind` | 契约 `kind`(§3.2) | `integrate` 无对应(积分器不是模块,SS-3) |
| view 的 `mode` + epoch | `Edge.state_epoch`、`Task.state_version` | 02 §3 |
| BufferSpec | `Buffer{dtype,shape,stride,owner,memory_space,lifetime,version}` | 字段名逐一对齐 |
| `execution.trace`/determinism | Task.`profiling_id`、`is_capturable` 挂点 | V0 空置/常量(01 §7) |

## 7. SS 决定(2026-11-12 用户确认**全部采纳**;记录见
`docs/ADR_2026-11-12_KERNELCRAFT_V0_KICKOFF.md`)

| # | 决定(建议) | 理由 | 若推翻的影响 |
|---|---|---|---|
| SS-1 | JSON 为规范形态,YAML 仅人写前端 | 单 schema 防漂移;RFC §13 YAML 降级为便利层 | 双 schema 维护成本 |
| SS-2 | 效应/单位/accumulation/合法接线由**内建算子注册表**唯一给出;spec 只写 type/params/epoch 接线,写错即 P115 | 02 §3 "效应必填"的机械化:必填性由注册表结构保证,用户无从漏写、写错即拒 | 用户手写效应声明,负担与出错面增大;需改 §1/§3 |
| SS-3 | `integrator` 块由前端展开为 vv 四算子;用户不手写积分阶段 | 消除接线错误整类;VV 分期是编译器知识(RFC §7.1),不是用户输入 | 用户手写 vv,需 P112 反向放开 + R-06 更重 |
| SS-4 | `force_zero` 由前端自动插入(elaborated 标记);R-03 仍独立复查 | 免一类用户错误;验证不降级——缺陷注入在 IR 层构造(04 §3),不依赖用户写错 zero | spec 显式写 zero,P112 反向调整 |
| SS-5 | 能量:每产力算子独立 `energy_partial_op<k>` scratch(split_reduce),step 边界宿主端按**算子表序**求和;力:V0 内建算子恒 float64 `atomic_add`,`determinism_level=run_to_run` | 能量归约确定且可逐项对照(02 §5.3);力用 atomic 是 RFC 累积策略之一,bitwise 不宣称(02 §5.5),容差策略覆盖 | 换 zero_then_sum/split_reduce 力路径 → 改注册表与 kernel |
| SS-6 | LJ 为 plain truncation(无 shift、无 tail correction),1-2 排除;PBC 时 cutoff ≤ 盒半边长 | 数学钉死,oracle/kernel/OpenMM 对齐子集共用一套定义;对齐敏感项进容差标定历史 | 换 shifted-force → 全部 oracle 与已标定容差重标 |
| SS-7 | spec 只写单 step 通用形态(epoch 表达式);跨 step 推进由执行器负责,F 复用合法性由 R-06 静态判定 | spec 最小;02 §2 规则 5 的直接落地 | spec 展开多 step → 冗余且易漂移 |
