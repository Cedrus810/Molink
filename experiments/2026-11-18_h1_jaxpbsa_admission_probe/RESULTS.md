# H1-1:JAXPBSA 作为 observable_record 插件的确定性与平移实测(2026-11-18,181 2080 Ti)

计划:`docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` H1-1;判据背景:`physics/hamiltonianir/docs/adr/ADR-006-observable-record-plugin.md` 第 5 条。

## 做了什么

`probe.py`:S4 溶质(1835 原子),配置同 2026-11-15 A2 的 `fa`(fluctuation_allowance 3.79 Å),jaxpbsa 默认精度(32 位),
经 `molink/observer/entries/jaxpbsa.py:build` 在同一进程里建分析器;轨迹帧 0 与 9999 各:
- 同一帧重复调用 3 次,18 个字段 + flag 逐个比较 `repr`;
- 整个溶质刚性平移 d ∈ {0.01, 0.1, 0.25, 0.5, 1.0} Å,方向 x 与 (1,1,1)/√3,各字段相对未平移的变化。

启动前 181 GPU 0 %、无计算进程。build 100.8 s,每次分析 0.33–0.35 s;总耗时约 2 分钟。输出 `out/probe.json`,日志 `run.log`。

## 结果

| 项 | 帧 0 | 帧 9999 |
|---|---|---|
| 重复 3 次逐位相同 | 全部 19 个字段是 | 全部 19 个字段是 |
| 平移后 11 个能量 / SASA 字段的变化 | 全部 **0**(逐位相同) | 全部 **0** |
| 平移后 `margin_A` / `margin_lig_A` 的相对变化 | 最大 1.4e-14 | 最大 7.5e-15 |
| 平移后 iter / converged / sa_ok / flag | 都不变 | 都不变 |

## 读法

- **平移不变是精确成立的**,原因在 JAXPBSA 自己的契约:`online.py:10–12`"每帧只动坐标: 切溶质 → 质心归位到网格中心(`recenter_com`)"。
  网格大小与形状建一次不动,但每帧把溶质质心挪到网格中心,所以刚性平移在 fp64 里减掉,进 fp32 求解器前已经消失;
  `margin_*` 的 1e-14 是 fp64 质心运算的舍入。
- **更正**:此前"网格固定在空间里,平移改变离散化,大概率过不了 1e-10"(三层分工 ADR"未确认"§5(a)、ADR-006 第 5 条、
  施工计划 §3 第 2 条)是 Claude 读设计稿措辞"网格不动"推出来的,没看 `recenter_com`,**实测否定**。
- 对照现行门槛:`plugin_oracle_v1` 平移相对容差 1e-10、地板 `max(|x|, 1)`;本次最大 1.4e-14,余量约 7000×(ADR-003 要求 >100×)。

## 没覆盖到的

- oracle 实际用的平移量是 `_TRANSLATION_DELTA = (0.137, −0.211, 0.061) nm`(约 2.6 Å,`plugins/oracle.py:41`),本次最大 1 Å。
  按质心归位的机制应同样为 0,但没跑那个量。(H1-3 已覆盖:见下节,最大相对 3.8e-15。)
- 只测了 2 帧、默认 32 位精度、一张 2080 Ti;跨卡 / 跨精度的逐位相同不在本次范围(准入是同一进程内重复)。
- 转动不变性没测(现行 v0.1 门也不查转动)。

## H1-3:JAXPBSA S4 过 HamiltonianIR 准入(2026-11-18,181 2080 Ti)

`admit_s4.py`:声明 `molink/observer/manifests/jaxpbsa_hir_declaration.json`(手写,18 个分析字段 + `flag` 文本列),
入口 `molink.observer.entries.jaxpbsa:build_hir`(nm→Å 薄适配);体系 = HamiltonianIR 语料 S4 溶质(1835 原子,真空,ADR-005);
坐标 = S4_dry.dcd 帧 0;与 MOLINK manifest(`jaxpbsa_observer.yaml`,SASA 单位已改 `angstrom**2`)比对,`flag` 作 runtime 列。
启动时 181 上另一窗口的 pytest(PID 475803)占着卡,脚本等它结束(13:59:27)才启动。

结果 `out/admission_s4.json`:**admitted**,用时 17.3 s(XLA 编译缓存已由 probe.py 预热)。静态 7 项、oracle 4 项全部 pass;
oracle 平移量 (0.137, −0.211, 0.061) nm(约 2.6 Å)下最大相对变化 3.8e-15(门槛 1e-10)。

## H1-6 第一次端到端(2026-11-18 16:50,181 2080 Ti;`e2e_s4.py`,输出 `out/e2e/`)

| 步 | 结果 |
|---|---|
| 准入 + 登记(登记目录 = 本实验 `registry/`) | admitted,19.0 s;平移相对 3.8e-15 |
| 运行 A:带 admission 块 | 退出 0,2 帧;meta `admission.status = admitted`,无警告 |
| 运行 B:同实例去掉 admission 块 | 退出 0,2 帧;meta `admission.status = not_admitted` |
| retire 后运行 C | **退出 2**,`HI-PLG-008: plugin 'jaxpbsa_online' was retired …`,没写结果文件;history = admitted, retired |
| A、B 逐位比较 | **不相同**:两帧(step 5550500、5551000)的 13 个能量 / SASA / margin 列都不同(相对约 1e-3),第 2 帧 `iter_c` 10 vs 9 |

读法:差异从第 1 帧就有,说明两次运行喂给分析器的坐标不同,也就是 MD 本身两次不一样——不是准入核对造成的
(分析器对相同输入逐位确定,见 H1-1;两次运行的 observer 代码路径相同,只多了启动前的核对)。
OpenMM 8.5.2 CUDA 的 `DeterministicForces` 默认 `'false'`(当场查询),`s4_driver.py` 没开它,所以力的累加顺序两次可以不同。
**这是比对设计的缺陷,不是被测代码的问题;但"MD 不确定是唯一原因"还没有用能区分的实验确认**——需要开 `DeterministicForces` 重跑 A、B。

## H1-6 第二次端到端(2026-11-18 16:55,用户"可以";只改 `s4_driver.py`:CUDA 属性加 `DeterministicForces: "true"`)

第一次的产物改名保留:`out/e2e_run1/`、`registry_run1/`、`e2e_run1.log`。本次输出 `out/e2e/`、`registry/`、`e2e.log`。

| 步 | 结果 |
|---|---|
| 准入 + 登记 | admitted,14.9 s;平移相对 3.8e-15 |
| 运行 A(带 admission 块)/ 运行 B(不带) | 都退出 0,各 2 帧 |
| A、B 逐位比较(step、time_ps、18 个分析列、flag,共 21 列;不比 4 个计时列) | **完全相同**(差异列表为空) |
| retire 后运行 C | 退出 2,`HI-PLG-008: plugin 'jaxpbsa_online' was retired at 2026-11-18T16:56:08+0900 …`,没写结果文件;history = admitted, retired |

结论:第一次 A/B 不同的原因是 MD 两次不一致(OpenMM CUDA `DeterministicForces` 默认关)——两次运行之间唯一的改动就是打开它,
差异随之消失,这是能区分的检查。准入核对不改变 observer 的结果。**H1 全链(准入 → 登记 → 运行 → 退出 → 再跑被拒)在 S4 上跑通。**
