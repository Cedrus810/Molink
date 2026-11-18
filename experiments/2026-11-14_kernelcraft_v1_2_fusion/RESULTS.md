# KERNELCRAFT V1-2:融合候选生成 + 合法性(2026-11-14)

用户:"继续 5090 开始"(5090 补跑 V1-1 后继续)。计划:`docs/KERNELCRAFT_V1_PLAN_DRAFT.md` §4 V1-2。纯 Python,无 GPU。

## 做了什么

`compiler/kernelcraft/analysis/fusion.py`:
- `propose(ir, constraints)`:从过 Verifier 的 StepIR 生成候选 → 合法性 → lowering 查表,输出
  `accepted` / `not_lowerable`(合法但无预编译实例,执行时回退 B1 unfused)/ `rejected`(附诊断)。
- 候选:**batch**(同 type、彼此无依赖路径,当前只对 cv_distance_bias、cv_contact_bias)、
  **chain**(逐元素算子沿 RAW 边首尾相接;无实例时取能实例化的最长前缀并重新过合法性)。
- 合法性规则(诊断码 KC-F00x,ref 为规则号):
  | 规则 | 内容 | 出处 |
  |---|---|---|
  | FL-1 | chain 内不得跨 PHYSICAL 边;batch 成员间不得有任何边 | 02 §4 PHYSICAL 边;RFC §3.2 第 1 条 |
  | FL-2 | 全局归约边界(rmsd、energy_reduce、kinetic_energy、force_zero、需全局 C 的 contact)不进 chain;batch 只允许单一可批量 type | RFC §2.1、§3.1 F5 |
  | FL-3 | 组收缩后依赖图仍为 DAG(组外节点不得夹在成员之间) | 融合合法性的标准条件 |
  | FL-4 | 用户约束 `no_fuse` / `no_reorder` / `deterministic` | RFC V1 新增能力 |
- 约束暂由 API 传入;spec schema v0 无字段(V1 schema 升级时再加)。

## 验收

```
openmm_8.6_dev 与 openmm_dev 下 pytest compiler/kernelcraft/tests → 167 passed, 2 skipped
tests/fusion/test_fusion.py → 13 passed
```

- md64 + 4 distance + 4 contact(两类交替)+ rmsd:接受 3 组——distance ×4 → `kc_tpl_distance_batch`、
  contact ×4 → `kc_tpl_contact_batch`、vv_v_half+vv_x → `kc_tpl_kick_drift`;rmsd、energy_reduce、kinetic_energy、
  force_zero、LJ 不进任何组;无拒绝、无 not_lowerable。
- 负向(D-7,每条规则都被命中):
  - force_zero + cvd0 作 chain → FL-1(清零次序 PHYSICAL 边)+ FL-2;
  - vv_v_half + vv_x 作 batch → FL-1(RAW 边,不独立);
  - vv_v_half2 + rmsd 作 chain → FL-2(全局归约边界);contact 进 chain、batch 混 type → FL-2;
  - vv_v_half + vv_v_half2 作 chain → FL-3(vv_x 与整个力块夹在中间,收缩成环);
  - no_fuse / no_reorder(distance 与 contact 交替 → 不连续)/ deterministic(合并多个 atomic 写者)→ FL-4;
    `deterministic` 下 propose 只接受 VV 链,两个 batch 进 rejected。
- K0/K2/K8/K32:k 个 CV 中同类数 > 1 的全部进 batch。
- 同输入两次 propose 输出逐字节相同。

## 读法 / 遗留

- FL-3 的诊断按"夹在中间的每个组外节点"逐条列出,信息正确但冗长;是否合并成一条,待定。
- 融合计划尚未接入执行器:按 accepted 组发射模板 kernel、身份变换 gate(fused vs unfused 逐项对照)属 V1-3。
