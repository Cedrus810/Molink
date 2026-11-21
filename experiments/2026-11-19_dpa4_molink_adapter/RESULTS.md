# DPA4 DeepmdForce 经 MOLINK `openmm_force` 适配器接入（2026-11-19，181，2080 Ti）

用户原话（2026-11-19）："那么 就是直接给人家直接接molink 里面也是可以的"；"先这么走。 openmm_dpa4c 就是 openmm_dev 克隆出来的分支"；对"要我开始写 DeepmdForce 接入 MOLINK 的那一层吗？……一份 manifest，加一个返回 DeepmdForce 的 builder，再走 MOLINK 的 manifest 校验"答"可以"。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `molink/forces/__init__.py` 文件头 | builder 契约（签名、runtime 做什么） |
| `molink/forces/entries/dpa4_deepmd.py` 文件头 | DPA4 实例配置的键（`periodic` 必填的原因） |
| 本文 §1 | 端到端结果；第一次运行的 bug |

## 0. 做了什么

| 文件 | 内容 |
|---|---|
| `molink/forces/__init__.py` | `adapter.type: openmm_force` 的 force_provider 接入：`attach(system, manifest, instance)` = manifest 校验 → 按 `adapter.options.builder`（"module:attr"，契约 §4.2 的写法）取 builder → `builder(instance, system)` → 核对返回值是 `openmm.Force` → 按实例 `force_group` 设组 → `addForce`，返回下标。`import molink` 不带进 openmm |
| `molink/forces/entries/dpa4_deepmd.py` | DPA4 builder：实例键 `model`（.pt2）、`symbols` / `symbols_file`、`charge`、`multiplicity`、`periodic`（必填）、`nativeml_python`；调 OpenMMML-DPA4C 的 `openmm_nativeml.DeepmdForce`（那个仓不改） |
| `molink/forces/manifests/dpa4_deepmd.yaml` | `abi_version 0.2`、`force_provider`、`same_step`、physics 单位与 `conservative_gradient`、`in_process`、`critical_path: true`、`adapter: openmm_force / torch`；不写 `side_effects` → 按契约 §3.1 降为 opaque |
| `tests/test_forces_openmm_force.py` | 10 个：manifest 通过校验且为 opaque；单个 / 多个 Force、force group；坏 builder（返回非 Force、空、找不到、格式错）；坏 group / kind / adapter；先校验 manifest；DPA4 builder 的实例检查（在导入插件之前） |
| `e2e.py` | 真 GPU：经 MOLINK 建的 DeepmdForce 与直接手写构建的比 |

## 1. 结果

测试：`openmm_dev/bin/python -m pytest tests/test_forces_openmm_force.py tests/test_manifest_v02.py tests/test_manifest.py`（改 `periodic` 前 41 passed；改后本文件 10 passed）。

端到端（`e2e_181.log`；`openmm_dpa4c` 只运行；phaseA md 构型 306 原子水，mixed，无 NonbondedForce；`.pt2` 2 档 sm_75）：

| | 结果 |
|---|---|
| MOLINK 建的 vs deepmd 参照 | \|dE\| 6.7e-4，max\|dF\| 2.3e-3 |
| 直接构建 vs deepmd 参照 | \|dE\| 4.5e-4，max\|dF\| 1.9e-3 |
| MOLINK 建的 vs 直接构建 | \|dE\| 2.2e-4，max\|dF\| 1.8e-3（MOLINK 那个自己重复计算 1.8e-3） |
| 100 步 Verlet | 两边末态势能 −20471953.114 / −20471953.115，13.21 / 13.20 ms/步 |
| 报错路径 | 元素数 305 对 306 粒子 → `ValueError: dpa4_deepmd: 305 symbols for a System with 306 particles` |

**第一次运行的 bug（`e2e_181_run1_periodic_bug.log`，已修）**：builder 里 `periodic` 默认取 `System.usesPeriodicBoundaryConditions()`；这个值由 System 里已有的 Force 决定，`attach` 时 System 还没有 Force，返回 False → DeepmdForce 被建成非周期，能量差 937 kJ/mol、力差 1.4e3。改为实例必填，不再推断；修后同一脚本结果如上表。

## 2. 没做

- `molink run` 还不能执行 force_provider（`cli.py` 照旧报"validates but is not executable"）；`attach` 目前给写 Python 的人直接调用。
- 没在 fulda 上跑这个端到端（DeepmdForce 本身在 fulda 已测过，见 `experiments/2026-11-19_dpa4_fulda/RESULTS.md`）。
- 没做 HamiltonianIR 准入（H1 那套是 observer 的 `observable_record`；force_provider 的准入类别没有）。
