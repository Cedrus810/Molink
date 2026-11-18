# ADR-002: OpenMM 后端采用 CustomBondForce 逐对适配器

状态:已接受(2026-10-26)· 影响里程碑:M1 · 取代:初版 CustomNonbondedForce 方案

## 背景

M0 语义要求:每个 selected pair 恰好计一次,PBC 下取最小镜像。在
OpenMM 8.5.2 上实测(CPU 与 Reference 平台):

1. `NonbondedForce` 与 `CustomNonbondedForce` 在 `NoCutoff` + 周期盒下
   **不做**最小镜像(跨界 pair 按原始位移 2.3 nm 计,期望 0.2 nm);
2. `distance()` / `periodicdistance()` 函数在 CustomNonbondedForce 表达式
   中不可用(构造期可解析,Context 编译期报 unknown function);
3. `CustomBondForce` 默认同样不镜像,但
   `setUsesPeriodicBoundaryConditions(True)` 后**精确**最小镜像
   (实测跨界 pair:−173.669320 kJ/mol,与闭式值一致)。

## 决策

每个能量项映射为一个 CustomBondForce,显式枚举该项 selected pairs,
每对一条 bond,per-bond 参数携带 (k, r0) / (eps, sig) / (q1, q2)。
真空时不启用 usesPBC。

## 后果

- 与 NumPy kernel 的逐对算术 1:1 对应 → parity 达机器精度
  (实测能量 5.6e-17 / 力 1.2e-15,阈值 1e-10);
- 每 term 一个 Context,逐项能量/力直接可对照;
- 规模上限:O(对数) 条 bond,精确但仅适合小体系;邻居表策略属 M5;
- 驱动层做 λ 端点混合(与参考语义一致,不进 OpenMM 积分)。
