# Developer Guide

> 当前整体设计和后续任务 Gate：[PROJECT_DESIGN.md](PROJECT_DESIGN.md)。
> 实现路径：[architecture.md](architecture.md)；本轮续接：[HANDOFF_2026-11-13.md](HANDOFF_2026-11-13.md)。

> 面向在本仓库上继续开发的工程师/agent。环境规矩见 `docs/adr/ADR-001`;
> 语义契约见 `docs/semantics.md`;审计入口见 `docs/HANDOFF.md`。

## 0. 环境与铁律

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
$PY -m pytest          # 全部测试;零安装(pyproject pythonpath=src)
./hamir ...            # CLI
```

- **永远不安装**包到任何环境(ADR-001);新依赖出现时先问,不要 `pip install`。
- **不做 git 操作**,除非用户当次明确允许。
- 每个物理/语义决定写 ADR;每个错误码进 `docs/semantics.md` §5(append-only)。

## 1. 加一个物理算子(M1+ 的标准动作)

以 `operators/harmonic_bond.py` 为模板:

1. `operators/` 新建类,继承 `EnergyOperator`,填全:
   `param_contract`(名称+规范单位)、`expression`、`differentiability`、
   `assumptions`、`allowed_selections`——四件套缺一不可(施工规矩 2)。
2. 注册进 `operators/__init__.py` 的 `_OPERATORS`。
3. `hir/schema.py` 的 `M0_OPERATORS`(或当前版本集合)同步 + 对应测试断言
   (`test_registry_matches_schema_lock`)。
4. `backends/numpy_ref/kernels.py` 加 kernel(能量+力,`F=-∇U`,PBC 用
   min-image,奇点 raise `HI-EVL-002`)。
5. golden 手算测试(期望值注明来源)、FD 互检、
   OpenMM/JAX 映射(如果后端支持;不支持走 capability 拒绝,码 HI-CAP-003/004)。
6. 若扩张了 M0 范围 → 先写 ADR。

## 2. 加一个后端

1. `backends/<name>/adapter.py`,构造时调 `check_capability`
   (不支持就 raise `HI-CAP-00x`,**禁止静默近似**)。
2. 输出必须是 `EnergyReport`(逐项 U/F/dU/dλ),term 顺序 = 声明顺序。
3. 测试:`tests/cross_backend/` 加 parity 文件,阈值进
   `tolerance_policies/` 新策略(阈值=实测+余量,校准范围写进文件)。
4. capability matrix(`evidence/m1/capability_matrix.json` 的生成逻辑)加列。

## 3. 加一条验证规则

1. `validation/rules.py` 新类,继承 `ValidationRule`:`id`、`applicable`
   (不适用要给 `inapplicable_reason`)、`check` → `CheckOutcome`。
2. 需要算梯度则 `needs_interpreter = True`(只有结构规则全过才运行)。
3. 注册进 `M0_RULES`;缺陷注入测试加对应缺陷类;报告字段不动(§5.2 契约)。

## 4. 加一个优化 pass

1. 继承 `OptimizationPass`:前置条件可检查、apply 不改声明物理。
2. `run()` 自带数值验证门(位级相等);任何 pass 输出完整 provenance。
3. 在 `passes/safe.py` 之外的新 pass 必须先有误差模型 ADR(M5 之前
   只接受可证安全的规范化类变换)。

## 5. 容差与校准纪律

- 阈值永远 = 实测最差残差 × ≥100 余量;实测值、校准范围、stencil 历史
  写进策略文件。**禁止拍脑袋定万能阈值**(ADR-003)。
- 换数值方法(如 FD stencil)必须更新 `stencil_history` 并重校准。

## 6. 测试基础设施

- `tests/helpers.py`:共享生成器——改动它必须重跑
  `tests/properties/test_oracle_crosscheck.py`(独立 oracle 锚定)。
- `tests/oracle.py`:独立实现,**不许 import 本包**;它坏了等于没锚。
- 性质测试用 hypothesis:`max_examples` 保持小(登录节点),derandomize。

## 7. 缓存与决策落盘

- JAX 编译缓存:`backends/jax/cache.py`,key 按 §8.1;改动 key 组成 =
  破坏性变更,要在 ADR 里说明迁移。
- Autotuner 决策:`runtime/autotuner.py`,正确性门在计时之前;新候选
  必须先过门才能参与计时。
