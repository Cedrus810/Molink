# HamiltonianIR — 物理语义编译与验证底座

[English](README.md) | [简体中文](README.zh.md)

面向异构分子模拟算法的物理语义编译与验证底座。

让算法携带明确的物理声明接入体系，描述它计算什么、覆盖或替换哪些相互作用，
以及输出如何使用。长期设计将这些契约连接到编译、验证、替换与变化后的重验。
当前软件阶段为物理语义驱动的算法组合与验证原型。

- [整体设计与后续验收](docs/PROJECT_DESIGN.md)：当前设计基线(v0.2,2026-11-13)。
- [已实现架构](docs/architecture.md)。
- [可执行语义、规范单位与错误码](docs/semantics.md)。
- [施工方案与实现日志](docs/CONSTRUCTION_PLAN.md)。
- [预印本草稿](docs/PREPRINT_DRAFT_2026-11-10.md)与[预印本正文](docs/PREPRINT_TEXT_2026-11-10.md)——2026-11-10 工作稿。
- [先行工作审计](docs/PRIOR_ART_AUDIT_2026-11-02.md)。
- [原研究与实施计划](docs/RESEARCH_AND_IMPLEMENTATION_PLAN.md)：历史 v0.1。

状态:**M0–M4 已实现**(NumPy 参考解释器、OpenMM 与 JAX 后端、验证引擎、
MIR pass),2026-10-26 验收发现的缺陷 A1–A9 已修复。**插件底盘初版 P1/P2
已实现**：声明准入、静态与行为检查、原生项整体替换，以及 NumPy 参考求值。
支持的物理刻意保持最小——谐振键、Lennard-Jones(无截断)、直接库仑(无 PME)、
线性 lambda 插值、真空/正交最小镜像 PBC。模型与参考实现为 float64;
OpenMM 的 GPU 平台按声明的 mixed 精度策略运行(`docs/semantics.md` §2a)。

插件尚未接入 OpenMM/JAX。MOLINK 边界目前为实验契约与 mock 消费端，最终分工
仍待确定。积分器、轨迹、完整插件生命周期和实现/权重/依赖变化后的失效管理
属于后续工作。当前求值将 observable 排除出总量，dynamics/reweighting 均进入
总量；真实动力学接入需要区分采样势和重加权输出。

全量测试最近记录为 **219 passed**(2026-11-10 证据重建;2026-11-13 文档轮另
定向重跑了三个插件/验收测试文件,72 passed)。

## 下一步

按设计基线 §10 的任务顺序:一个**真实算法参考闭环**(有人真用的算法从准入
到求值)→ 组合与更新语义 → 真实执行后端 → 最小生命周期与论文证据。首个
真实算法尚未选定;角色输出、插件类型与 MOLINK 正式协议需先出对应 ADR 再实现。

## 零安装用法

包从不装进任何环境。所有命令在仓库根目录、对着只读的 `openmm_dev`
conda 环境运行:

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python

# 跑测试套件
$PY -m pytest

# hamir 命令行(等价:PYTHONPATH=src $PY -m hamiltonianir ...)
./hamir validate examples/m0_demo.json
./hamir inspect examples/m0_demo.json --show-units --show-energy-terms
./hamir evaluate examples/m0_demo.json --positions examples/m0_demo_positions.json \
    --backend numpy --observables energy,forces,dudlambda
./hamir check examples/m0_demo.json --positions examples/m0_demo_positions.json \
    --rules units,force-gradient,lambda-gradient
./hamir reproduce evidence/m0/reproducers/case_0001.json
```

## 可复现性

- 规范单位:长度 nm、能量 kJ/mol、电荷 e、质量 u、时间 ps、温度 K。
  规范模型与参考路径为 float64，其他后端遵守声明的精度策略。
- 环境指纹:`scripts/env_fingerprint.py` 生成 `reproducibility/manifest.json`;验证报告内嵌其哈希作为 `environment_id`。
- 报告不含时间戳;相同环境 + 相同输入给出字节级一致的报告。

## 目录结构

 annotated 目录树见 `docs/CONSTRUCTION_PLAN.md` §3.1。

## 许可证

MIT——见 [LICENSE](LICENSE)。
