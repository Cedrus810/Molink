# MOLINK 边界探针 — 结果记录(2026-11-13,探针性质,非定案)

> 用户当次原话:"做一做。。。代码试试看 → HamiltonianIR 与 MOLINK 的分工边界
> HamiltonianIR 类似于插件管理软件/插件管理平台?"
>
> 本目录是用**跑起来的代码**回答这两个问题的探针。不修改产品代码路径
> (唯一例外见 §4 的一个 bug 修复),不产生任何调度主张——设计讨论 §3
> 否定过的理解 #2(HamiltonianIR 从角色推调度决策)在这里被明确反向遵守:
> 契约里**不含任何调度字段**。

## 1. "是不是插件管理平台?"——接近,但不准

插件管理平台(app store / package manager)管四件事:装、卸、依赖、版本。
HamiltonianIR 的插件底盘(P1/P2)做的是另一件事:

- 它**不**回答"插件怎么装进来跑起来"——那是 MOLINK 这类 runtime 的活;
- 它回答的是**"你声明的物理是不是真的、进了 H 之后算没算重、顶掉了谁、
  出问题能不能定位到它"**。

更准的类比:**哈密顿量层的海关 + 认证机构 + 编译器**,不是插件管理器:

| 底盘做的事 | 平台类比 | 现状 |
|---|---|---|
| 声明 → 静态检查 → 黑盒 oracle → 机器可读拒绝报告(P1, ADR-004) | 入关申报 + 查验 | ✅ 34 测试 |
| 过审插件并入求值、displaces 整体替换、role 逐项生效、时效门(P2) | 认证后放行 + 持续持有凭证 | ✅ 15 测试 |
| 注册表、依赖升级重验、踢走/顶替/归档(P3) | 管理平台的那一半 | ❌ 未做(DESIGN_DISCUSSION §4.3 蓝图) |

所以"插件管理"那一半恰好是**还没做的 P3**;已做的两半是"验"和"塞",
而这两半正是 MOLINK 自己 ARCH(§line 589)承认不做的:
"调度器只能解决执行架构,不能把不合适的物理方法自动变成正确的势函数"。

## 2. 分工边界——探针跑出来的版本

```
Hamiltonian / Thermodynamic Program
        │  (声明: 每项算什么、什么角色、顶掉谁)
        v
HamiltonianIR ─── 塞进去 / 验证 / 编译(重编译逻辑, 用户 11-02 原话)
        │
        │  molink_facing_contract.json   ← 唯一的边界工件
        │  = 已验证的物理事实 + 组合约束(逐项 inventory、
        │    displacement、role、channel 恰好一次、单位、
        │    oracle 见证、content hash)
        │  ≠ 调度计划(有意不排: 顺序/设备/流/驻留全部不写)
        v
MOLINK 形状的 runtime ─── 模块 ABI + 调度 IR + legality + 异构链接
        │                  (molink ARCH §4.1: 模块带调度, 不带最终调度权)
        v
OpenMM / CUDA / JAX
```

边界工件两侧的措辞直接写进了 `molink_facing_contract.json` 的
`boundary_protocol` 字段:`hamiltonian_ir_settles`(9 条物理事实)与
`runtime_decides`(5 条执行决策,含"stepping/integration 目前双方都
没有——如实缺口")。

**为什么这个切法不违背两条已否定的理解:**
- 不违背 #1(只留 HIR+验证、后端交出去):探针里编译/求值
  (`evaluate_with_plugins`)留在 HamiltonianIR 内完成;
- 不违背 #2(角色推调度):契约把 role 作为**声明事实**转述,
  顺序/设备一个字段都没给;mock 消费端明确打印"这些仍是我的"。

## 3. 探针证据(全部实跑,2026-11-13 本机,openmm_dev)

场景 = examples/m0_demo.json + 两个插件:

1. `gaussian_pair_bias`(examples 自带,bias/reweighting,**加项**模式);
2. `coulomb_minimage_replacement`(本探针手写,electrostatics/dynamics,
   **顶替**模式,displaces `coulomb`,独立实现:自写循环、自抄常数、
   min-image、排除 O–H 分子内对)。

实测:

| 检查 | 结果 |
|---|---|
| 两插件准入 | 全过(`plugin_oracle_v1`,最差实测力残差 1.7e-11 / 1.6e-11) |
| 顶替差分对照(新实现 vs 被顶替原生项) | **\|ΔE\| = 0.000e+00**(159.1143329820) |
| 合并求值一致性 | 160.5540570236 kJ/mol,与手算期望差 0.000e+00 |
| 累加序 | bonds → lj → coulomb_minimage_replacement → gaussian_pair_bias(固定) |
| 契约确定性 | 两次生成 sha256 逐字节一致(`877853ea…`) |
| 全套回归 | 217 passed(登录节点口径,与 11-10 handoff 一致) |

差分对照在调试中**真实抓过一次错**:第一版替换插件忘了排除 O–H 对,
oracle 五项自洽检查全过(它验插件自洽),但差分对照差 1006.361 kJ/mol
立刻定位——这就是 DESIGN_DISCUSSION §4.3.2"新实现跑同一套检查就能顶替,
旧实现做差分对照"的活体演示。

## 4. 探针顺手抓到的平台 bug(已修,1 行)

`src/hamiltonianir/plugins/static_checks.py` **没有导入
`PluginAdmissionError`**:`bind_params` 在参数缺失/多余时 raise 的
异常变成 NameError,被 `run_static_checks` 的兜底 except 捕获后:
错误码靠 `getattr(exc, "code", "HI-PLG-006")` 碰巧兜对,但诊断消息被
替换成 `"name 'PluginAdmissionError' is not defined"`——**217 个测试
全绿是因为测试只断言码、不断言消息**。修复 = 补一行 import;修复后
消息恢复为设计意图(`missing=['q1'…], unknown=['H1'…]`,探针实测)。
全套 217 passed 无回归。

## 5. 这个探针没有定案的事(等用户)

1. **契约格式只是探针形状**(`0.1-probe`):字段够不够 MOLINK 侧吃,
   要对齐 MOLINK 的模块契约 v0.2 / 调度 IR 词汇——本文没有替用户定。
2. 与 MOLINK 的最终分工(调度决策归属)仍是 DESIGN_DISCUSSION §4.6.1
   的未决问题;本探针只演示了一种**不越界**的切法。
3. 落到产品需要 ADR:契约导出器进 `src/`(哪个模块、CLI 形态)、
   是否作为 P3 治理的一部分,均待拍板。

## 6. 文件清单

| 文件 | 角色 |
|---|---|
| `boundary_probe.py` | HamiltonianIR 侧:admit → 差分对照 → 合并求值 → 导出契约 |
| `plugins_src/coulomb_minimage_replacement.py` | 顶替模式插件(独立实现,min-image,排除 O–H) |
| `molink_facing_contract.json` | 边界工件(机器可读,无时间戳,两次生成逐字节一致) |
| `mock_runtime_view.py` | mock 消费端:打印"收到什么 / 必须服从什么 / 仍归我什么" |
| `FINDINGS.md` | 本文 |
