# 施工计划:JAXPBSA 走通"准入 → 运行 → 退出"(TODO[H1],2026-11-18)

> 状态(2026-11-18):**H1-0…H1-6 全部完成**;§3 决定点全部已定。剩下的限制见文末"未确认"。Claude 起草,kasuga 窗口。

## 必读(开工前全部读完)

| 文件 | 为什么读 |
|---|---|
| `physics/hamiltonianir/docs/adr/ADR-006-observable-record-plugin.md` | 已接受的观测插件形状与 oracle 检查,H1-2/H1-3 照它施工 |
| `physics/hamiltonianir/docs/semantics.md` §7、§7a | 现行准入 v0.1:callable 契约、硬门、observable 在求值中的处理 |
| `physics/hamiltonianir/docs/PROJECT_DESIGN.md` §6、§8 | 身份五类、生命周期(H1-4 登记 / 退出) |
| `experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md` | H1-1 实测:JAXPBSA 确定性与平移不变 |

## 0. 用户原话

- 2026-11-16:"补 至少要有一个真实算法完整走一遍：先过 HamiltonianIR 准入👉 属于完全 新的算法 比如 jaxpbsa    然后不用了我就可以拆了 （这是molink 和 HamiltonianIR 共同支持的 是吧"
- 2026-11-16:"HamiltonianIR 类似插件管理软件？ 大概这样  包括qmmm 是否合理 他也要管理的"
- 2026-11-18(会话开头的施工区域表,节选,见 `docs/archive/handoffs/HANDOFF_2026-11-18.md` §0):"我的优先级是:先补通用 runtime 和统一契约,再贯通一个算法的准入—运行—退出,接着做 KERNELCRAFT→OpenMM 宿主接入。"
- 2026-11-18:"可以 那么我们施工施工"(对"要我先把这条写成施工计划吗?")
- 2026-11-18:"A"(对"JAXPBSA 每帧 20 列,按哪种形状准入?A 新类别 `observable_record` / B 沿用 `energy_term` 只准入 ΔG")
- 2026-11-18:"可以"(对"ADR-006 按这个草稿定下来可以吗?")
- 2026-11-18:"可以 整理整理  文档 重新revise 一下 文档 归档过时的部分"(对"[平移判据]按这个定可以吗?"——即沿用 v0.1 平移门)
- 2026-11-18:"A  别hash  毕竟稍微升级版本就折腾一下会疯"(对"登记里怎么判断'插件还是不是准入时那一个'?A 逐字段比较 / B 沿用 hash")
- 2026-11-18:"可以了"(对"ADR-007 按这个草稿定下来可以吗?")
- 2026-11-18:"A"(对"查登记是可选的,还是强制的?A 可选:实例写了 admission 块才查 / B 强制")

## 1. 目标与验收

JAXPBSA 在线 MM/PBSA 作为一个**观测插件**:先过 HamiltonianIR 准入并登记;`molink run` 只运行已准入、未退出的插件;
退出后再运行被拒,登记里留着旧声明、身份与证据(PROJECT_DESIGN §8:"拆掉时保留旧声明、实现身份与证据")。

## 2. 已核实的现状(2026-11-18 读代码 / 实测)

| 事实 | 出处 |
|---|---|
| 插件形状只有 `kind="energy_term"`,callable 返回 float 或 (float, forces) | `src/hamiltonianir/plugins/schema.py:52`、semantics §7 |
| 黑盒硬门:逐位确定、有限、(有解析力时)FD 残差 ≤ 1e-6、平移相对 1e-10(分母 `max(|E|, 1)`,平移量 (0.137, −0.211, 0.061) nm) | `tolerance_policies/plugin_oracle_v1.json`、`plugins/oracle.py:41`、`:217`–`:237` |
| 准入报告带 `declaration_hash` / `system_hash`;求值时两者不符即 HI-PLG-007 | `plugins/admission.py`、semantics §7a |
| 没有注册表 / 退出动作 | PROJECT_DESIGN §8 |
| 体系导入只认真空 NoCutoff;S4 的溶质(1835 原子)已能导入 | semantics §2b、PROJECT_DESIGN §9 |
| MOLINK 侧 JAXPBSA 已能作为 observer 运行(S4 与同步路径逐位相同) | `molink/observer/` |
| JAXPBSA 同进程重复调用 19 个字段逐位相同;平移 0.01–1 Å 后能量 / SASA 字段逐位不变、`margin_*` 相对 ≤ 1.4e-14(每帧质心归位,`JAXPBSA/jaxpbsa/online.py:10`–`:12`) | H1-1 `RESULTS.md` |
| MOLINK manifest 里 SASA 单位 `A^2` 被 `parse_unit` 解析为 `ampere ** 2`,应为 `angstrom**2` | ADR-006"后果";2026-11-18 实测 |

## 3. 决定点

| # | 问题 | 结论 |
|---|---|---|
| 1 | 插件形状 | **已定(用户 2026-11-18"A")**:新类别 `observable_record`,ADR-006 已接受 |
| 2 | 平移判据 | **已定(用户 2026-11-18"可以")**:沿用 v0.1 平移门(`plugin_oracle_v1`,相对 1e-10,分母 `max(|x|, 1)` 规范单位),逐个 `quantity` 字段查;依据 H1-1 实测最大 1.4e-14,余量约 7000×(ADR-003 要求 >100×) |
| 3 | 登记身份怎么判 | **已定(用户 2026-11-18:"A  别hash  毕竟稍微升级版本就折腾一下会疯")**:逐字段比较;草稿 `physics/hamiltonianir/docs/adr/ADR-007-plugin-registry-and-retire.md`(用户 2026-11-18"可以了",已接受) |
| 4 | MOLINK ↔ HamiltonianIR 接口 | **已定(用户 2026-11-18:"A")**:可选——实例写了 `admission` 块才查登记(`molink/observer/admission.py` 调 HamiltonianIR `check`);没写照跑,meta.json 标 `not_admitted`。正式接口仍另立 ADR(三层分工 ADR §4 待定 2) |

## 4. 施工步骤

| 步 | 做什么 | 验收 | 机器 | 进度 |
|---|---|---|---|---|
| H1-0 | HamiltonianIR `ADR-006` 观测插件 | 用户审 | — | ✓ 2026-11-18 已接受 |
| H1-1 | 实测确定性与平移 | 数字给用户,定 §3 第 2 条 | 181 冒烟 | ✓ 2026-11-18,见 `RESULTS.md` |
| H1-2 | schema + 静态检查(`ObservablePluginDoc`、单位解析、与 MOLINK manifest 一致);semantics.md 同变更更新,错误码只追加 | HamiltonianIR 全套照旧通过 + 新单测;`A^2` 声明被拒 | 181 CPU | ✓ 2026-11-18:全套 272 passed(原 244 + `tests/unit/test_plugin_observable.py` 28);MOLINK 两份 manifest 的 `A^2` 已改 `angstrom**2`,observer 测试 68 passed |
| H1-3 | oracle:返回形状 / 类型、有限、确定性、逐字段平移门 | 演示插件与 JAXPBSA 各一例;错误声明被拒且错误码稳定 | 181 | 演示插件与各拒绝模式 ✓(同上 28 个测试);JAXPBSA S4 实例 ✓ admitted(11 项检查全过,平移相对 3.8e-15;`experiments/2026-11-18_h1_jaxpbsa_admission_probe/out/admission_s4.json`) |
| H1-4 | 最小登记:准入 → 登记(声明、身份、报告);退出 → 标记退出、保留历史 | 登记 / 退出 / 再登记;身份变了要求重准入 | 181 CPU | ✓ 2026-11-18:`plugins/registry.py`(ADR-007),`tests/unit/test_plugin_registry.py` 10 个;HamiltonianIR 全套 282 passed;semantics §5 加 HI-PLG-008、新增 §7c |
| H1-5 | `molink run` observer 路径查登记:未准入 / 已退出 / 身份变了 → 拒跑并给原因 | 三种拒跑 + 一次正常运行 | 181 CPU(假入口) | ✓ 2026-11-18:`tests/observer/test_admission_run.py` 5 个(未写块 / 已准入 / 未登记 007 / 已退出 008 / config 变了 007);MOLINK 全套 191 passed |
| H1-6 | 端到端:JAXPBSA S4 准入 → `molink run` 短跑 → 退出 → 再跑被拒 | 整条链跑通;结果与 observer 现有路径逐位相同 | 181 冒烟 | ✓ 2026-11-18:准入 → 登记 → 运行 → 退出 → 再跑被拒(008)跑通;开 `DeterministicForces` 后带 / 不带准入的两次运行 21 列逐位相同(第一次没开,MD 两次不一致;`RESULTS.md` H1-6 两节) |

- 规模:全部冒烟规模,不需要 5090 / PBS。
- 不做:多插件互审、依赖升级自动重验、沙箱隔离、MLP 类插件(三层分工 ADR"未确认"§6 的缺口另排)。
- JAXPBSA 仓不改(主工程冻结);入口沿用 `molink/observer/entries/jaxpbsa.py`。
- MOLINK manifest 的 `A^2` → `angstrom**2`:H1-2 时改,改前告诉用户。

## 未确认(Claude 推断)

- ~~oracle 实际平移量约 2.6 Å,H1-1 只测到 1 Å~~ H1-3 实跑 oracle(2.6 Å):最大相对 3.8e-15。
- 准入 oracle 在进程内执行插件代码:JAXPBSA 在准入进程里加载 JAX、建分析器约 100 s(181 实测);是否放进 worker 进程,H1-3 看实测再说。
- 运行时只核对 HamiltonianIR 声明与登记;声明的 `entry_point`(准入用,JAXPBSA 是 `build_hir`)与 MOLINK manifest 的 `process.entry`(运行用,`build`)是否同一份代码,没有自动核对——JAXPBSA 两者是同一个 `build`,靠写法保证。
- `config` 里如果有"运行中才生成的文件"的路径(如假入口的 `started`),准入时它是普通字符串、之后变成文件,会被当成阻断类变化。JAXPBSA 的 config 全是输入文件,不受影响;遇到再定规则。
- 准入时比对的 MOLINK manifest 字段之后若被改动,运行时不会再比(manifest 不在 ADR-007 的身份里)。
