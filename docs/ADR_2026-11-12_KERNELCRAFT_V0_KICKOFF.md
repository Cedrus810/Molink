# ADR:KERNELCRAFT V0 开工决策(O-1/O-2/O-3、SS-1…SS-7)

- 日期:2026-11-12
- 状态:**已采纳**。用户当次确认:套件 03 §1 纪律下的四问(AskUserQuestion)选择
  + 指令"准备施工起来"。
- 上游:`docs/KERNELCRAFT_DESIGN_SUITE.md` §4(冲突清单)/§6(决策纪律);
  `docs/KERNELCRAFT_CONSTRUCTION_PLAN_V0.md` §1;`docs/KERNELCRAFT_STEP_SPEC_V0.md` §7。
- 记录体例:本仓 ADR 此前为编号引用制(如 ADR-002,ARCH/施工计划时间表),无独立
  文件;本篇按套件 §6"补 ADR 说明理由"的要求落为独立文件,文件名带日期。

## 背景

KERNELCRAFT 设计套件(00–06)完成后,03 §1 列了三个开工前必须由用户裁决的开放
决策(O-1 落点、O-2 语言、O-3 范围),05 细化又引入七条 spec 层设计决定(SS-1…SS-7,
05 §7)。用户 2026-11-12 指示"准备施工起来",并当次逐项确认如下。

## 决定

| # | 决定 | 选择 | 理由(记录用) |
|---|---|---|---|
| O-1 | 代码落点 | **`compiler/kernelcraft/`** | 对齐 ARCH §4.2 Codegen/AOT 层与 `compiler/` 占位;与 molink 主包分离,将来可独立演化 |
| O-2 | V0 IR/分析/Verifier 实现语言 | **Python 分析层 + CUDA C++ 执行器** | 批次 0–2 登录节点无 GPU 全绿、迭代快,合本仓脚手架惯例;**偏离 RFC §12.1(纯 C++20)**——执行器及 V1+ 的 runtime/backend 仍按 RFC 用 C++/CUDA,本偏离不改变 RFC 的层与 IR 语义 |
| O-3 | V0 算子范围 | **V0 只用内建算子**;spilopelia/JAXPBSA/SEXTANT 接入属**后续版本**(用户原话:"未来接") | V0 边界最小;RFC V1+/V3 的 Plugin Capability Contract 已为接入预留设计位置 |
| SS-1…SS-7 | 05 §7 七条 spec 层决定 | **全部按建议采纳** | ① JSON 规范形态+YAML 前端;② 效应/单位/接线由算子注册表唯一给出;③ integrator 前端展开;④ force_zero 前端插入(R-03 仍独立复查);⑤ 能量 split_reduce/力 float64 atomic(run_to_run);⑥ LJ plain truncation、1-2 排除、cutoff≤半盒边;⑦ 单 step 通用形态+计划携带输入(positions@t/forces@t),R-06 静态溯源 |

## 影响

- 03 §1 开放决策表关闭,批次 0 当日开工(2026-11-12);批次 3/4/6 仍等 03 §2 的
  GPU 节点与 sm 架构(不阻塞 0–2)。
- RFC `KERNELCRAFT_ARCHITECTURE_AND_ROADMAP_v0.1.md` §12.1 已加注指向本 ADR。
- 套件索引 §4 冲突清单关闭;05 §7 表头改为已定。
- **不影响**:契约 v0.2、molink 主包与既有测试、生产环境 `openmm_dev`
  (零安装,D-1;批次 0 为纯新增文件 + 只读运行其解释器)。
