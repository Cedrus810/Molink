# KERNELCRAFT 语义(V0):状态 epoch、效应模型、Verifier 规则书

> 上游:RFC §1.1/§1.2/PART IV;架构:[KERNELCRAFT_ARCHITECTURE_V0.md](KERNELCRAFT_ARCHITECTURE_V0.md)。
> 本文是 V0 编译器"能不能被信任"的根据:每个 Verifier 规则都必须机器可判定、
> 且有负向测试证明它真的会报错(04 §3)。
>
> 状态:已实现(Verifier 批次 2,2026-11-13);验收见 `docs/archive/docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`。

## 1. V0 语义对象全集

单 GPU、固定粒子数、给定拓扑、无 PME/约束/压力耦合(RFC PART I V0)。
带 epoch 标签的状态对象:

```text
positions(t)         : DeviceArray<Vec3, N>
velocities(t)        : DeviceArray<Vec3, N>
forces(t)            : DeviceArray<Vec3, N>        # 累积目标,先清零后累加
box(t)               : Mat3                        # V0 固定不更新,但仍带标签
observable_out(k)    : HostVisible accumulation    # 批量拷回
```

**V0 刻意没有**(出现即非法输入,报 `KC-E0xx`):`neighbor_list(epoch)`、
`constraint_state(t)`、`rng_state(step)`、lambda/参数 epoch 更新。
预留字段位(RFC §1.1),语义规则 V2/V3 再定;邻居表语义直接复用
MOLINK `docs/NEIGHBOR_LIST_DESIGN.md` 的结论,不另起炉灶。

`positions(t+1)` 与 `positions(t)` **不自动**合并为同一可覆盖缓冲:只有
liveness/alias pass 证明旧版本不再被任何后续节点读取、且对应异步 kernel
已完成后才允许地址复用(RFC §1.1)。V0 干脆**不做地址复用**(arena V1),
每个版本独立 buffer——把"复用"从 V0 的错误空间里整个删掉。

## 2. 状态 epoch 规则

1. 每个 buffer 实例携带 `(name, epoch)`,epoch 为**单调递增整数**,
   身份判定用 epoch + `run_id`/`seq`,不用内容 hash(契约 v0.2 §2)。
2. 写产生新 epoch:节点写出 `positions(t+1)` 不等于改写 `positions(t)`;
   两者是否同址是 liveness 决定,不是语义决定。
3. 读绑定 epoch:每个节点输入声明读哪个 epoch;声明缺失 = 解析错误。
4. epoch 有效性随控制流:V0 无分支、无循环内重排,DAG 拓扑序即全序,
   epoch 静态可判定;引入运行时分支(graph family 切换)是 V2 的事。
5. 力的复用:`F(x_t)` 可跨 step 复用,当且仅当其 epoch 链能追溯到
   当前 `x_t` 的产生节点且中间无参数/盒变更节点(R-06)。V0 无参数更新,
   该链就是纯坐标版本链。

## 3. 算子效应模型(step 内细化,对齐契约字段)

RFC §1.2 的 `OperatorDescriptor` **不另立 manifest**:它是 MOLINK 契约中
Schedulable/Compilable 模块 `stages`/`side_effects` 字段的 step 内细化
(套件索引 §3)。V0 全部算子内建,效应**必填**(没有 Opaque 降级路径;
该路径留给外部插件,V1+ 按 ARCH §4.3 三类模块处理):

```text
OperatorStage {                       # 建议落点:模块 stages[] 的一项
  name, version
  kind        : force_provider | observer          # 对齐契约 v0.2 §3.2;
                                                   # V0 无 periodic_update
  inputs      : [BufferView<T, epoch>]
  outputs     : [BufferView<T, epoch>]
  effects     : Read | Write | AtomicAdd | Reduce | Zero | MutateState
                # V0 子集;ReadRNG/UpdateRNG/HostCallback/ExternalSync 预留
  domain      : PerParticle | PerBond | PerPair | Global
  accumulation: {policy: atomic | split_reduce | zero_then_sum,
                 dtype, overflow_guard}
  math        : {differentiable, conservative_force, precision_policy,
                 unit_contract}
  exec        : {inlineable*, capturable*, deterministic_level,   # V0 常量
                 temp_bytes, scratch_lifetime}
}
```

积分阶段(vv 四分段)是 step 内部算子,kind 记 `integrate`——**无契约 kind
对应**(契约管模块,积分器不是模块),仅由前端 elaboration 生成、用户 spec
不得手写(05 SS-3);`force_zero` 同理(SS-4)。V0 kind 全集:
`force_provider | observer | integrate(仅前端)`。

关键语义(承 RFC §1.2):多个算子写同一 `forces(t)` buffer 时,效应模型
必须能区分三种合法情形——安全的 `AtomicAdd` 累积、先分 scratch 再稳定
归约(`split_reduce`)、先 `Zero` 再合并(`zero_then_sum`)——以及一切
非法混淆(见 R-03/R-07)。效应声明与实际 kernel 行为不符,由 04 §3 的
缺陷注入测试兜底验证。

## 4. Verifier 规则书(V0 全集)

每条规则:陈述 / 静态判定方法 / 诊断码 / 必备负向测试(04 §3 注入项)。
规则拒绝时必须输出**可读诊断**:违规节点 id、相关 buffer 与 epoch、
违反的规则号。

| 规则 | 陈述 | 判定 | 诊断码 |
|---|---|---|---|
| R-01 未定义读 | 任何读的 `(name, epoch)` 必须存在产生节点 | DAG 上检查每个输入边有对应写节点 | KC-E001 |
| R-02 非法覆盖 | 写 `X@e2` 时不得存在仍被后续节点读的 `X@e1`,e1≠e2,且两者同址(alias) | alias 图 + liveness | KC-E002 |
| R-03 力未清零 | `forces(t)` 被任何 `AtomicAdd/zero_then_sum` 写入前,必须存在 `Zero` 节点且排在所有累积之前 | 前序闭包检查 | KC-E003 |
| R-04 依赖环 | L2 依赖图必须是 DAG | 拓扑排序失败即报环(含 PHYSICAL 边) | KC-E004 |
| R-05 非法 inplace alias | 节点输入与输出同址且未声明为 elementwise 同映射别名 | BufferView 地址/区间重叠检查 | KC-E005 |
| R-06 陈旧力复用 | 复用 `F@e` 的节点,其 `e` 的坐标溯源链必须到达当前积分输入坐标 epoch,链上无失效节点 | 溯源链遍历 | KC-E006 |
| R-07 累积策略混淆 | 同一 buffer 在同一 epoch 上只允许一种 accumulation policy;`split_reduce` 的 scratch 不得被他人读 | 效应矩阵检查 | KC-E007 |
| R-08 单位/精度违约 | BufferView dtype/单位必须与 L0 contract 声明一致(如力 kJ/mol/nm、float64 oracle 路径) | 类型/单位静态检查 | KC-E008 |
| R-09 观测越权 | observer 只能读其调度边界之前已产生的 epoch;不得产生力/状态写 | kind × effects 检查(对齐契约 §3.2:observer 从不写回) | KC-E009 |
| R-10 | *(预留:RNG 流次序,V3)* | — | — |

**PHYSICAL 边**(承 ARCH §6.2):V0 至少两类——积分器对"本步力"的同步依赖
(VV 的 `v(t+1/2)` 必须用 `F(x_t)`,不允许用未完成的力分量)、
力累积对 `Zero` 的次序依赖。它们不是数据读写可推导的,必须显式建边;
R-04 对其同等生效。

**非法变换示例**(RFC §2.1 V0 可判子集,Verifier 必须拒绝并给出规则号):
约束前算力(无约束域,预留)、把 RMSD 类全局归约当 per-particle kernel
(R-09/R-07 拒绝)、依赖 RNG 的节点自由重排(预留)、未经声明删除同步边界
(PHYSICAL 边缺失 → R-04/R-01 拒绝)。

### 4.1 逐条实施细则(批次 2 的实现规格)

上表是索引;每条规则在此给出:判定算法(数据来源:06 §2.3 效应矩阵、
06 §2.4 DAG)/ 诊断模板 / 负向测试编号(04 §3 的 NT-xx,注入在 IR 层
构造)/ 防误报(必须通过的合法形态)。诊断对象统一格式见 05 §5。

**R-01 未定义读(KC-E001)**
- 判定:沿稳定全序扫描,维护每 buffer 的"已定义 epoch 集"——先预置计划
  携带输入(05 §2:`positions@t`、`forces@t`);`write`/`zero` 即登记;
  `atomic_add` 仅当同 epoch 已有 `zero` 在前才计入(与 R-03 联动)。
  每个 read view 查集,查不到即报。
- 诊断模板:`{"code":"KC-E001","node":"op-0007","instance":"positions@t+1",
  "why":"无产生写"}`。
- 负向:NT-04。防误报:`vv_f` 读 `positions@t+1`(`vv_x` 已产出);携带输入
  由计划输入集预置(05 §2),forces 溯源交 R-06,不算未定义。

**R-02 非法覆盖(KC-E002)**
- 判定:V0 无地址复用(§1)——**任何非空同址声明即拒**(注入通道:
  `BufferSpec.alias_policy`);liveness 版判定(旧版 last_use ≥ 新版 def)
  随 V1 arena 引入再细化。
- 诊断模板:buffer 名 + 同址声明内容。
- 负向:NT-03(**仅 IR 层可构造**,05/06 §6)。防误报:V0 合法 spec 零触发。

**R-03 力未清零(KC-E003)**
- 判定:对每个被 `atomic_add` 写(或声明 `zero_then_sum`)的实例:存在
  `zero` 节点,且全序上位于该实例**所有** `atomic_add` 之前。
- 诊断模板:实例 + 缺 zero / zero 序位晚于首个 add 的具体节点。
- 负向:NT-01。防误报:`energy_partial_op<k>`(split_reduce,单写者)不要求
  zero;本 step 力块的 zero 与 adds 都指向 `forces@t+1`(携带输入 `forces@t`
  不再清零——它由上一 step 尾部力块产生,05 §2;zero 由前端保证 ≠ 免检,
  SS-4)。

**R-04 依赖环(KC-E004)**
- 判定:对含 PHYSICAL 边的全图跑 Kahn;残余节点集非空即环,输出环成员与
  相关边类型。
- 负向:NT-09(含"PHYSICAL 边成环"变体:zero 与 add 互相排序)。防误报:
  同实例的 `atomic_add` 彼此不建边(06 §2.4 注)——两条 CV 同时累积
  `forces@t` 是合法平行,不构成环。

**R-05 非法 inplace alias(KC-E005)**
- 判定:任一节点 input.instance == output.instance 且非"elementwise 同映射"
  (V0 注册表无此情形,05 §3 接线列)→ 一律拒。
- 负向:NT-05。防误报:`vv_v_half` 读 `velocities@t` 写 `velocities@t+1`——
  不同 epoch 实例,不触发。

**R-06 陈旧力复用(KC-E006)**
- 判定(单 step 通用计划的**移位等价式**,06 §2.0):①`forces@t+1` 的每个
  `atomic_add` 写者必须以 `positions@t+1` 为坐标输入,且不得读
  `positions@t`(读到即"复用上一 step 的力"缺陷本体);②`positions@t+1`
  必须存在 overwrite 产生者(`vv_x`)——力块移位一个 epoch 即产生携带
  输入 `forces@t` 的模板(执行器 epoch 推进下承接,06 §2.7);③链上失效
  节点集 V0 为空(参数/盒变更字段位预留)。任一不满足即拒。
- 诊断模板:复用消费节点 + 溯源链摘要 + 失配点(产生模板不符 / 存在
  失效节点)。
- 负向:NT-02。防误报:合法 VV 链——`forces@t` 由上一 step 尾部力块产生
  (输入 `positions@t`),step 间推进由 06 §2.7 承接,计划层一次判定。

**R-07 累积策略混淆(KC-E007)**
- 判定:每实例写者策略集合(mode 派生:atomic/split_reduce/zero/overwrite)
  必须落入合法模式之一——`{atomic}`、`{zero, atomic}`(zero_then_sum,
  02 §3)、`{split_reduce}`、`{overwrite}`、`{zero}`;`split_reduce` 的
  scratch 只允许边界归约算子(`energy_reduce`)读。
- 负向:NT-06。防误报:`forces@t` 恒 atomic(SS-5);`energy_partial_op<k>`
  恒 split_reduce、单写者。

**R-08 单位/精度违约(KC-E008)**
- 判定:静态表检查——BufferSpec.unit ∈ contract.units;算子参数单位 ∈
  05 §3 允许标注;dtype 与 `precision.policy` 一致(V0 执行轨道 float64);
  record 单位由注册表给出(distance CV → nm、energy → kJ/mol)。
- 负向:NT-08。防误报:`dt_ps`(ps)、`masses`(u)在白名单;oracle 轨道
  float64 与执行轨道精度是两回事(§5.1 双轨),不得互相报错。

**R-09 观测越权(KC-E009)**
- 判定:kind=observer ⇒ effects ⊆ {Read, Reduce},且 Reduce 写仅允许指向
  自身 scratch 与 record buffer(对齐契约 §3.2:observer 从不写回力或状态);
  其读实例的产生方全序序位必须在本 observer 之前(V0 observer 恒排全序末)。
- 负向:NT-07。防误报:`rmsd_observer` 的两阶段归约(块内部分和 → 全局)
  同属一个 observer 算子群,读/写自身 scratch 合法;前端生成的边界观测
  `energy_reduce`、`kinetic_energy`(2026-11-13 加)写 owner 为 runtime 的
  record buffer(`energy_total` / `kinetic_energy`)合法。

**R-10**(预留:RNG 流次序,V3)——不实现、不测试;出现占位诊断码
KC-E010 仅用于防误占。

## 5. 数值语义

1. **双轨精度**:oracle 轨道恒为 float64(单方 CPU 实现);执行轨道的
   精度策略在 step spec 中**一次性固定**(RFC PART I V0:双精度或混合),
   V0 推荐全程 float64 起步,混合精度作为第二配置进入。
2. **容差纪律**(承 RFC §6.2):epsilon/tau 在容差策略文件中逐项声明,
   **绝不混用 absolute 与 relative**;文件版本化、带标定历史
   (格式沿 HamiltonianIR `tolerance_policies/*.json` 的成熟纪律)。
3. **身份变换对照**:no-fuse(即 V0 全部)与未来 fused 计划的数值比较
   harness 在 V0 落地(fused 侧 V1 才有输入),逐项比较能量/力/逐算子
   中间量,不做"总量对得上就算"。
4. **非保守力纪律**:V0 全部内建势为保守力,NVE 判据适用;一旦引入
   thermostat/Langevin(V3),NVE 能量漂移判据**不得**继续套用(RFC §15.3),
   此条提前写死防止未来误用。
5. **浮点重排不免费**:不同求和次序的力累积**不**宣称 bitwise 等价
   (RFC §2.1);等价声明只能来自容差策略内的逐项比较结论。

## 6. 语义边界:V0 明确不管什么

- 邻居表有效期、verlet skin、容量守卫(V2,复用 MOLINK 邻居表设计)。
- 约束(SHAKE/SETTLE/RATTLE)及其 barrier 语义(V2,RFC §7.2)。
- PME/FFT 边界(V2,RFC §9:cuFFT 恒为 opaque library region)。
- RNG、thermostat、barostat、MTS(V3,RFC §7.3)。
- 多设备、跨进程、与 MOLINK runtime 的运行时协作(V1+;V0 的"接入"
  仅限 IR 节点结构可映射)。
