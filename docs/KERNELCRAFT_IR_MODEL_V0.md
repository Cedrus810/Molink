# KERNELCRAFT IR 数据模型与 pass 规范(V0)

> 上游:语义 02(不变量与 Verifier 规则书)、架构 01 §1–§2/§5(pipeline 与
> 模块划分)、ARCH §6.2(Task/Edge/Buffer 字段名)、施工 03 批次 1/4;输入
> 规范见 [05](KERNELCRAFT_STEP_SPEC_V0.md)。本文是批次 1(数据结构与
> pass)与批次 4(dump/trace)的产物设计。
>
> 状态:已实现(批次 1、4,2026-11-13);05 §7 SS 决定已由用户确认。
> 验收见 `docs/archive/docs/ACCEPTANCE_2026-11-13_KERNELCRAFT_V0.md`。

## 0. 总则

- **语言中立**:本文用伪结构表示,字段名即实现字段名;实现语言按 O-2 定案
  (01 A-8),定案不改字段名。
- **确定性分层**(细化 D-6,规定每类工件的复现要求):

  | 层 | 工件 | 复现要求 |
  |---|---|---|
  | 计划层 | IR JSON、DOT、epoch 表、liveness 表、验证报告 | **字节级一致**(同环境+同输入) |
  | 执行层 | trace events、bench 数据 | 统计可复现;**时戳绝不进计划层工件** |

- **身份与命名**:节点 id = `op-XXXX`(spec 算子表序,elaboration 插入的
  算子接在表尾、按插入序);buffer 实例 = `name@epoch`;均不用 hash(D-5)。
- **稳定全序**:一切 pass 的遍历、tie-break、序列化顺序 = "spec 算子表序 +
  Kahn tie-break(表序)"(01 §3 单 stream 全序的静态对应物)。
- **序列化纪律**:JSON `sort_keys` + 2 空格缩进 + UTF-8 + 结尾换行;DOT 属性
  按固定表序输出;计划层工件不含时戳、绝对路径、主机名(I8)。

## 1. 数据结构

### 1.1 BufferSpec(buffer 推导目录;对齐 ARCH §6.2 Buffer)

| 字段 | V0 | ARCH §6.2 对应 |
|---|---|---|
| `name` | ✓ | —(Buffer 无名字段,V1 以 id 对齐) |
| `dtype` | ✓ 恒 float64(V0) | ✓ |
| `shape` | ✓ `[N,3]` 或 `[1]` | ✓ |
| `stride` | ✓ 恒 contiguous | ✓ |
| `unit` | ✓(05 §1 contract.units) | —(契约 physics 字段) |
| `owner` | ✓ `runtime` \| `operator:<name>`(energy scratch) | ✓ |
| `memory_space` | ✓ 恒 `device`;record 类恒 `host_visible` | ✓ |
| `lifetime_class` | ✓ `persistent_state` \| `temporary_stage` \| `host_visible_output` | `lifetime` |
| `alias_policy` | 预留(V0 无地址复用,02 §1) | ✓ |
| `version` | 预留(实例级 epoch 表承担,见 §2.2) | ✓ |

状态 buffer(`positions`/`velocities`/`forces`/`box`)为
`persistent_state`,`owner: runtime`;`box` V0 恒不更新但仍带 epoch(02 §1)。

### 1.2 BufferView

```text
BufferView { instance : "name@epoch",           # 必带 epoch(05 §2)
             mode     : read | write | zero | atomic_add | reduce,
             range    : full }                    # V0 恒全量;分块预留
```

### 1.3 OperatorNode

```text
OperatorNode {
  id            : "op-XXXX"
  name          : spec 名(elaborated 节点由前端命名,如 "vv_v_half")
  type          : 05 §3 清单值
  kind          : force_provider | observer | integrate   # integrate 仅前端(05 SS-3)
  elaborated    : bool          # true = 前端生成(vv、force_zero、energy 归约)
  params        : {...}         # 05 §3
  domain        : PerParticle | PerBond | PerPair | Global
  inputs        : [BufferView]
  outputs       : [BufferView]
  effects       : [Read|Write|AtomicAdd|Reduce|Zero]      # 注册表给出(05 SS-2)
  accumulation  : {policy, dtype}                          # 力:atomic;能量 scratch:split_reduce
  exec          : {inlineable, capturable, deterministic_level}  # V0 常量(01 §7)
  kernel_binding: {symbol, arch}                           # 批次 3 填;批次 1 空置
  energy_scratch: "energy_partial_op<k>"                   # 产力算子有(SS-5)
  guards, module_ref, profiling_id, cost_model, is_capturable: 预留字段位(01 §7)
}
```

### 1.4 Edge(字段名逐字对齐 ARCH §6.2)

```text
Edge { src, dst, type : RAW | WAR | WAW | PHYSICAL,   # V0 产生集(01 §1)
       state_epoch, required_memory_visibility,       # 后者 V0 恒 "kernel"
       marker,               # 可选语义标记;V0 仅 "force_boundary",其余缺省
       instance }            # V0 补充字段(ARCH §6.2 Edge 无名字段):本边
                             # 所在 buffer 实例;Verifier 诊断(02 §4)引用它
```

`EVENT`/`COLLECTIVE` 预留(V1/V4)。

### 1.5 StepIR(顶层)

```text
StepIR { schema_version, run_id, meta{created_by_pass_set},
         buffers: [BufferSpec], operators: [OperatorNode], edges: [Edge],
         topo_order: [op-XXXX…], epoch_table, liveness,
         effect_matrix, accumulation_policies, alias_same_instance_ops,
                                                  # 效应/别名 pass 产物(§2.3;批次 2 Verifier 消费)
         diagnostics: [] }
```

(计划层 meta 不含 spec 路径/时戳——I8。)
```

## 2. Pass 规范

每 pass 固定栏目:输入 / 输出 / 算法要点 / 不变量 / 失败。pass 序列与
01 §2 的 V0 取舍一一对应;诊断码引用 05 §5(P 层)与 02 §4(E 层)。

### 2.0 Elaborate(批次 1 新增;输入 05 的 spec)

- 输入:过 schema + P1 校验的 StepSpec 对象;输出:StepIR 骨架(算子、
  buffer 目录、边未建)。
- 展开顺序**固定**(可复现;= 算子表 list 序):① 状态 buffer 目录(+
  半步实例 `velocities_half`)→ ② `vv_v_half`、`vv_x` → ③ `force_zero`
  (写 `forces@t+1`,SS-4)→ ④ 用户算子按表序:**力类统一落位到力块**
  (读 `positions@t+1`、写 `forces@t+1` + 各自 energy partial 与 record
  buffer;view 的 epoch 由落位统一重写,id/name/params/相对顺序保持,I6),
  observer 保持声明落位(t)。record buffer 命名 `{record}.{算子名}`,epoch
  随所属算子落位(CV 力类 → t+1,observer → t)→ ⑤ `vv_v_half2` →
  ⑥ 边界归约 `energy_reduce`(读全部 energy partial → `energy_total@t+1`)→
  ⑦ 动能观测 `kinetic_energy`(读 `velocities@t+1` → `kinetic_energy@t+1`;
  2026-11-13 加,用户:"可以 加进IR 看看";与 ⑥ 同一时刻,供 H = K + U)。
  V0 **无独立 `vv_f` 算子**:力评估段 = ③+④(RFC §7.1 中步形式;其结果
  作为下一 step 的携带输入 `forces@t`,R-06 溯源)。
- id 序与 list 序不同(§0):用户算子按 spec 表序编号,elaborated 接尾按
  插入序;**Kahn tie-break 用 list 序**(§2.5)。
- 不变量 I6:只增不改——用户算子 id/name/params/相对顺序保持;力类 view
  落位 epoch 统一重写(t→t+1),observer 保持 t;`elaborated: true` 全量标记。
- 失败:此 pass 前置已完成 P 层校验,不再产出新诊断。

### 2.1 Contract/单位检查(L0)

- 输入 StepIR 骨架;对每个 BufferSpec/params 核对单位 ∈ contract.units,
  力类输出恒 kJ/mol/nm;`precision` 与 dtype 一致(02 §5.1)。
- 失败:KC-E008(R-08 的 L0 前置;E 码由 Verifier 统一复核)。

### 2.2 Epoch SSA 指派

- 算法:按全序扫描算子;输入 view 按 buffer+epoch 组合为实例引用
  (05 §2 分离字段语法);
  写产出 `name@(max_epoch(name)+1)`(02 §2 规则 2);无产生方的
  `positions@t`/`forces@t` 预置为**计划携带输入**(05 §2),`forces@t`
  同时登记为 R-06 溯源输入。
- 输出:`epoch_table`: `{name: [{epoch, produced_by, consumers[], kind:
  in_step | carried_in}]}`;`velocities_half@t` 标 `in_step`。`box@t` 无
  view 消费者(由 kernel 隐式读取),表中记 carried_in/无消费者。
- 不变量 I2;失败:同一 `(name, epoch)` 两个写产生方 = 结构冲突,KC-E00x
  交 Verifier(实现上先在 SSA 内部断言,再由 R-01/R-02 复核)。

### 2.3 效应/别名分析

- 构建**效应矩阵** `instance × {R, W, AtomicAdd, Reduce, Zero}` 及每实例的
  accumulation policy 集——R-03/R-07 的直接数据源。
- 别名:V0 无地址复用(02 §1)→ 唯一 alias 来源是"同一节点输入输出同
  实例"(R-05);别名图 V0 退化为恒空 + R-05 专项检查。
- 输出:效应矩阵、alias 检查结果;失败码 KC-E003/E005/E007。

### 2.4 依赖 DAG 构建

边生成规则表(前事件按全序在前,后事件在后;实例 = `name@epoch`):

| 前事件 → 后事件 | 边 | 说明 |
|---|---|---|
| write/zero/atomic_add(x@e) → read(x@e) | RAW | 数据依赖 |
| write/zero(x@e) → write/zero(x@e) | WAW | V0 罕见(预留) |
| read(x@e) → overwrite-write(x@e) | WAR | V0 无 overwrite;规则预留(06 §2.7) |
| zero(x@e) → atomic_add(x@e) | **PHYSICAL** | 02 §4:清零次序不是可推导读写 |
| 力块全部产力算子(`forces@t+1` 的写者)→ `vv_v_half2` | **PHYSICAL**(`force_boundary`) | 02 §4:积分对"本步力"的同步依赖;与逐条 RAW 并存,双保险 |

注:同实例的 `atomic_add` **彼此不建边**——交换意图(浮点舍入差由容差策略
覆盖,02 §5.5);发射序仍由全序固定,不引入伪依赖。携带输入(`positions@t`、
`forces@t`)无计划内产生边;`forces@t` 的溯源合法性由 R-06 单独判定
(02 §4.1),V0 计划层不建跨 step 边。R-04 对含 PHYSICAL 边的全图生效。

- 输出:`edges` + `topo_order`(Kahn,tie-break 表序);失败 KC-E004。

### 2.5 Liveness(仅 trace,不做复用)

- 定义:实例区间 = [首次产生事件序位, 最后读事件序位](全序坐标)。
- 输出:`liveness`: `{instance: {def, last_use, lifetime_class}}`;
  feed 03 批次 4 的 buffer 生命期 dump(RFC V0 必须实现清单)。
- 不变量 I4;arena 分配明确不做(V1,02 §1)。

### 2.6 Verifier(批次 2;规则书见 02 §4 及其 §4.1 逐条细则)

- 输入:StepIR 全量 + 效应矩阵 + epoch 表;输出:诊断列表(可读、含规则号
  + 节点 + 实例 + epoch)或通过标记;**合法 spec 零误报**是验收项。

### 2.7 执行边界(批次 4 消费;执行层)

- 发射:`topo_order` 全序逐个 `cudaLaunchKernel`(单 stream,01 §3);
  PHYSICAL 边在全序下自然满足,`force_boundary` 额外以事件注释进 trace。
- 同步:每 step 末一次显式 `cudaStreamSynchronize`;record 批量拷回
  (01 §3);kernel 异步错误在同步点检查并安全停止(04 §1 守卫链)。
- 跨 step epoch 推进:step k 结束后全局 epoch 计数 t→t+1;`forces@t+1`
  由本 step 力块产生(V0 无独立 `vv_f`,§2.0)、供 step k+1 复用——该复用链的合法性在计划层由
  R-06 一次性静态判定(V0 无参数/盒变更节点,02 §2 规则 5),执行器不做
  运行时重判,但 trace 记录实际消费的 epoch 对(复核用)。boot step 0:
  先发射初始力块(zero + adds → `forces@0`),其后每个 step 重放同一计划。
- 写次数探针:每 kernel 的 launch 计数 + 每实例写事件计数,与计划层
  write_counts 断言核对(03 批次 4 验收"trace 与实际执行对得上")。

## 3. dump 与 trace 格式

### 3.1 JSON IR(计划层;字节级复现)

结构 = §1.5;键序、缩进按 §0 纪律。golden 文件按"示例 spec × 工件"逐份
入库(`tests/ir/golden/`),回归 = 字节比对(D-6)。

### 3.2 DOT 约定(计划层)

- 算子 = box(`id\ntype`),elaborated 加前缀 `elab:`;buffer 实例 = ellipse
  (`name@epoch`)。
- 边样式:RAW 黑实线;WAW 橙;WAR 紫;PHYSICAL 红虚线;跨 step 复用边灰
  虚线。属性输出序固定。

### 3.3 trace events(执行层;统计可复现)

```text
{ run_id, step, events: [ { seq, op_id, kernel_symbol, submit_t,
                            done_t, bytes_written_probe } … ],
  sync_boundary: {step_end_t}, records: {instance: value} }
```

`timeline`/`buffer_lifetimes`/`write_counts` 三个开关(05 §1)分别消费
trace events、liveness 表、探针计数。trace 含时戳,**只进执行层工件**。

### 3.4 诊断输出

统一对象见 05 §5;Verifier 的 E 层诊断在 02 §4.1 各规则给出模板。诊断
本身属计划层工件(无时戳),进验证报告。

## 4. MOLINK Task/Edge/Buffer 映射(V1 导出;无损性检查表)

| IR 对象 | ARCH §6.2 字段 | V0 取值 → V1 导出 |
|---|---|---|
| OperatorNode | Task.`id/kind/state_version/side_effects` | 直映;`kind` 需契约三类模块语境(V0 常量) |
| OperatorNode.`exec`/`is_capturable` | Task.`is_capturable/launch_constraints` | V0 常量(01 §7) |
| BufferView.mode | Edge 类型推导 + Task.`input/output_buffers` | 直映 |
| Edge | Edge.`src/dst/type/state_epoch/required_memory_visibility` | 字段名逐字相同;`EVENT/COLLECTIVE` V0 缺省 |
| BufferSpec | Buffer.`dtype/shape/stride/owner/memory_space/lifetime/version` | 1.1 表;`alias_policy` V1 |
| epoch_table | (无直接对应) | `state_epoch` 的取值域来源;导出时展进 Edge/Task |

结论:V0 StepIR → Scheduling IR 为**纯映射**,无信息丢弃;反向(用
Scheduling IR 重建 StepIR)不承诺。

## 5. 不变量清单(pass 间契约;Verifier 复查对象)

| # | 不变量 | 复查 |
|---|---|---|
| I1 | 每个读实例存在产生写 | R-01 |
| I2 | epoch 单调;写产生新 epoch | R-01/R-02 前置 |
| I3 | `topo_order` 恰含全部节点一次且与 `edges` 一致 | R-04 前置 |
| I4 | liveness 区间闭合(def ≤ last_use) | 内部断言 |
| I5 | 计划层工件字节级复现(同环境同输入) | golden 比对 |
| I6 | elaboration 只增不改:id/name/params/相对顺序保持;力类 view 落位 epoch 统一重写(t→t+1),observer 保持 t | 批次 1 正向测试 |
| I7 | PHYSICAL 边 V0 全集 = {zero→add, force_boundary} | R-04/Verifier |
| I8 | 计划层工件无时戳/路径/主机名 | dump 单测 |

## 6. 测试映射

- **正向(批次 1)**:05 §4 示例(及 C2/C3 落地后)→ IR JSON + DOT + epoch
  表 + liveness 的 golden 字节比对;同一输入重跑两次逐字节相等(I5)。
- **负向(批次 2)**:04 §3 的 NT-01…NT-09 **在 IR 层构造**——部分违规
  (R-02 同址覆盖等)在合法 spec 中不可表达,注入器直接产/改 StepIR
  (构建 `tests/verifier/defect_injection/` 的 IR 构造器);spec 层负向
  (NT-P 表)由批次 0 覆盖(05 §5.2)。两层合起来构成 D-7 的完整闭环。
