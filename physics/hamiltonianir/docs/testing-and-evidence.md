# Testing & Evidence

> 当前四层验证目标与证据边界见 [整体设计 §7](PROJECT_DESIGN.md#7-四层验证与证据)，
> 已有测试及历史结果见该文 §9。本文生成命令会写入证据目录，应作为独立工作执行，
> 文档更新不自动触发证据重建。

> 测试体系与证据生成;审计入口 `docs/HANDOFF.md`(声明→证据→复跑命令)。

## 1. 测试布局

| 目录 | 内容 | 依赖 |
|---|---|---|
| `tests/unit/` | schema/单位/核心/算子/解释器/序列化/CLI/pass/基础设施 | 无外部引擎(numpy_ref 之外全部 mock 不了就 skip) |
| `tests/properties/` | hypothesis 性质测试:F=-∇U、dU/dλ、动量守恒、oracle 交叉验证 | 固定小例子数(登录节点) |
| `tests/cross_backend/` | OpenMM parity(CPU+Reference 双平台)、JAX parity + autograd | openmm / jax,缺则整文件 skip |
| `tests/defect_injection/` | 缺陷检出 + 归约器 + 缺陷库验收 | 无 |
| `tests/corpus/` | 3 个 golden 体系 + **独立 naive oracle** 对照 | 无 |

两条独立锚线(防同源同错):
1. `tests/corpus/test_corpus.py::_naive_energy` — corpus 的纯标量双循环 oracle;
2. `tests/properties/test_oracle_crosscheck.py` — `tests/oracle.py`(零包内
   import)锚定共享生成器 `tests/helpers.py` 与 fuzzer 输出(能量逐项 + FD 力)。

## 2. 容差策略(`tolerance_policies/`)

| 文件 | 用途 | 阈值 | 实测最差 |
|---|---|---|---|
| `force_fd_v1.json` | F=-∇U / dU/dλ 有限差分互检(5 点) | 1e-6 | 8.4e-10 / 5.2e-13 |
| `m1_parity_v1.json` | NumPy vs OpenMM | 1e-10 | 5.6e-17 / 1.2e-15 |
| `m4_parity_v1.json` | NumPy vs JAX(+autograd) | 1e-9 / 1e-8 | ~1e-15 / 2.1e-16 |
| `autotune_gate_v1.json` | autotuner 候选正确性门 | 1e-8 / 1e-6 | 真后端 ≤2.3e-13 |

纪律:阈值 = 实测 × ≥100 余量,校准范围与 stencil 历史在文件里(ADR-003)。

## 3. 证据生成(全部确定性:无时间戳,重跑逐字节一致)

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
$PY scripts/make_m0_evidence.py        # evidence/m0/(8 文件 + manifest)
$PY scripts/make_m1_m4_evidence.py     # evidence/{m1,m2,m3,m4}/ + summary.json
$PY scripts/make_infra_evidence.py     # evidence/infra/(基础设施批次)
$PY scripts/export_schema.py --check   # schema 防漂移
$PY scripts/env_fingerprint.py         # reproducibility/manifest.json
```

- 报告结构:`docs/semantics.md` §6(schema_version、ir_hash、backend、
  environment_id、precision、checks[]);报告可哈希,`evidence/summary.json`
  锚定全部证据文件 sha256。
- 确定性验收:连续两次生成,diff manifest 应为空(M0 证据曾用此法验证)。

## 4. 复现器与 reproduce

- `hamir check ... --out-dir <dir>` 失败时写 `report.json` + `reproducer_XXXX.json`;
- `hamir reproduce <reproducer.json>` 重放并要求失败复现(exit 0 = 复现,
  exit 1 = 不再失败);system 文件哈希变化会显式告警。

## 5. CI

`.github/workflows/ci.yml` 已就绪(仓库建立后自动生效):pytest 全量 +
schema 防漂移 + M0 证据确定性检查。JAX 在 CI 里强制 CPU(`JAX_PLATFORMS=cpu`)。
