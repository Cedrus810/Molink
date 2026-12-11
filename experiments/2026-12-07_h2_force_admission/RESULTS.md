# H2：力模块（force_provider）的 HamiltonianIR 准入（2026-12-07）

用户 2026-12-07 先对"建议下一步做 H2"答"可以做起来"；看过 ADR-008 草稿的三个决定点后又答"可以做起来"。
设计稿 `physics/hamiltonianir/docs/adr/ADR-008-force-provider-admission.md`（已接受）；施工依据 `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §3；对应论文 `TODO[H2]`。全程没跑 git，改动未提交。

## 结论

- 力模块的准入闭环已经走通，第一例是 pair_mlp（jax_mlp 模块，kasuga01 2080 Ti，CUDA mixed）。具体经过：
  1. 声明（schema 0.3）通过；
  2. 6 项静态检查通过；
  3. 6 项 oracle 检查通过，oracle 用 `molink.forces.admission:evaluator` 建出实际运行时加载的那个 Force；
  4. 登记；
  5. `molink run` 先核对登记再运行，CUDA 200 步完成，`run.json` 记 `admission.status = admitted`；
  6. 把实例里的 `pjrt_plugin` 换成另一个文件后，`molink run` 退出码 2，报 HI-PLG-007，并点名 `config.instance.pjrt_plugin.path`。
- 测试：
  - HamiltonianIR 新增 10 个：schema、静态检查、oracle 的 3 个缺陷对照（力取反、拴在实验室坐标上、每次调用能量不同）、登记与退出、拒绝在 HamiltonianIR 内求值、周期体系导入。
  - MOLINK 新增 5 个（Reference 平台端到端）：准入 → 登记 → 运行 → 改实例拒跑 → 退出后拒跑；没有 `admission` 块时照跑；未登记时拒跑；demo_harmonic 因拴在 x=0 而在平移不变性一项被拒（负对照）；`attach()` 的 Python 入口。
- 整套测试（`JAX_PLATFORMS=cpu`，openmm_dev）：HamiltonianIR 292 passed（原 282 + 新 10），MOLINK `tests tests/observer tests/runtime` 262 passed（`pytest_hir.log`、`pytest_molink.log`）。
- `force_provider_gpu_v1` 已按实测校准，每项阈值都不低于实测最大值的 100 倍，见下表。按这套阈值，力的整体误差约为 max|F| 的 1% 时正好落在限上。

## 校准（`calibrate.py` → `calib.json`；pair_mlp，306 个原子的 1.5 nm 水盒子，cubic 和 md 两个构型）

| 量 | cubic | md | 阈值 | 余量 |
|---|---|---|---|---|
| 20 次重复求值的能量相对抖动 | 1.66e-8 | 3.35e-8 | 5e-6 | 149× |
| 20 次重复求值的力抖动（scaled） | 2.05e-6 | 2.10e-6 | 5e-4 | 238× |
| 力对五点差分的 residual（16 个原子，h = 1e-3 nm） | 1.95e-5 | 8.96e-5 | 1e-2 | 112× |
| 同上，h = 1e-4 / 3e-4 / 3e-3 | 2.2e-4 / 5.8e-5 / 7.1e-5 | 1.7e-4 / 3.2e-4 / 4.8e-5 | （步长取 1e-3） | |
| 缺陷对照：力 ×1.01 / 力取反（h = 1e-3） | 1.00e-2 / 2.00 | 1.00e-2 / 2.00 | | |
| 平移 / 最小镜像下的能量相对变化 | 7.9e-9 / 2.4e-8 | 1.1e-8 / 5.1e-9 | 5e-6 | 207× |

- 重复求值不是逐位相同的，所以 GPU 模块不能用 `plugin_oracle_v1` 的逐位确定性。这正是另立策略的原因（ADR-008 第 4 条）。
- 只校准了一个模型、两个构型、一张卡。第二例 DPA4 准入时要重新校准（策略文件里已注明）。
- 测量时 GPU 上有别的窗口的作业（`nve_long.py`）在跑。这一步只量数值，不计时，不受影响。

## 与 ADR-008 草稿的出入

- jax_mlp 的 ABI 规定位置和力是 float32，所以 pair_mlp 只能声明 `precision: mixed`；草稿里"FP64 导出走 `plugin_oracle_v1`"那半句不成立，已在 ADR 的实施记录里写明。double 这条路径由 Reference 平台的测试覆盖。
- HamiltonianIR 的 OpenMM 导入器原来只收真空体系，为此加了"没有能量项的周期体系"这一种情况（ADR-008 实施记录、`semantics.md` §7d）。

## 第二例 DPA4 与策略 v2（2026-12-07 晚；用户："好的 继续做"）

**结论**：DPA4（DeepmdForce，`frozen_dpa4_mini_graph_t2.pt2`，fp32 路径，openmm_dpa4c 环境）准入通过、已登记，经过如下：
- `molink run` 先核对登记，再在 CUDA 上跑 200 步（14.97 ms/步），`run.json` 记 `admitted`；
- 把 `charge` 从 0 改成 1 后，`molink run` 退出码 2，报 HI-PLG-007，点名 `config.instance.charge: 0 != 1`（`admit_dpa4.log`/`.err`、`admission_report_dpa4.json`）。

声明为 `precision: single`、`energy_zero: includes_reference_energies`。后者的依据是总能量约 −2.05e7 kJ/mol，与 MACE-OFF24 含 E0 时的量级相同。

**重新校准**（`calibrate.py` → `calib_dpa4.json`；同一个水盒子、两个构型、2080 Ti、CUDA mixed）：

| 量 | DPA4 cubic | DPA4 md | pair_mlp 最大 | v1 阈值 | v2 阈值 |
|---|---|---|---|---|---|
| 能量相对抖动 | 3.5e-11 | 1.9e-11 | 3.4e-8 | 5e-6 | 5e-6 |
| 力抖动（scaled） | 4.3e-7 | 6.6e-7 | 2.1e-6 | 5e-4 | 5e-4 |
| 力对差分，h = 1e-3 nm | **6.9e-4** | 2.5e-4 | 9.0e-5 | 1e-2（对 DPA4 只有 14 倍余量） | — |
| 力对差分，h = 3e-3 nm | 2.8e-4 | 1.8e-4 | 7.1e-5 | — | **3e-2（107 倍）** |
| 力对差分，h = 1e-4 / 3e-4 / 1e-2 | 6.0e-3 / 2.1e-3 / 5.1e-2 | 1.4e-3 / 7.5e-4 / 2.9e-2 | | | |
| 平移 / 最小镜像 | 2.1e-11 / 1.8e-11 | 9.2e-12 / 7.0e-12 | 2.4e-8 | 5e-6 | 5e-6 |

- v1 的力对差分阈值对 DPA4 只有 14 倍余量，不满足 ADR-003 的"至少 100 倍"，所以另立 **`force_provider_gpu_v2`**：步长 3e-3 nm（两个模型在这一档的最大值都是最小的），阈值 3e-2。v1 文件保留，标为被取代。oracle 现在用 v2。
- **代价**：力约 1% 的整体误差在 v2 下查不出（residual 约 0.01）；约 3% 时卡在限上。符号错、漏项（residual 约 2）照样拒。
- **已知的弱点**：能量类检查（确定性、平移、最小镜像）用的是相对 |E| 的量。DPA4 的 |E| 里含参考能，约 2e7，所以 5e-6 的相对限换算成绝对值约 100 kJ/mol，偏松。DPA4 实测只有 1e-11 量级，离限很远，但这个限本身检测不出 100 kJ/mol 以下的平移依赖。要收紧，得把度量改为绝对值或按原子数归一，需要另做决定。
- **pair_mlp 在 v2 下重新准入**：重新准入之前的核对被拒，报 HI-PLG-007，点名 `tolerance_policy_id: 'force_provider_gpu_v1' != 'force_provider_gpu_v2'`，这是策略版本变更时应有的行为。重新准入通过（h = 3e-3 时 residual 7.1e-5），登记历史保留 v1 那条（`registry/pair_mlp_cubic/history.jsonl`：admitted v1 → superseded → admitted v2）。v2 下 `molink run` 照常运行，改实例后拒跑（`admit_pair_v2.log`）。
- 测试：`test_plugin_force_provider.py` 加 `test_plugin_registry.py` 共 20 passed；`tests/test_forces_admission.py` 5 passed。

## fulda RTX 5090 与策略 v3（2026-12-07 晚；用户："fulda 跑一下啊？"）

`fulda/run_fulda.sh`：PID 267378，21:10–21:12，exit=0；启动时 GPU 空闲。pair_mlp 用 12-04 的 fulda 构建重新 jaxc 出 sm_120 产物；DPA4 用 11-19 冻结的 `frozen_dpa4_mini_graph_t2_sm120.pt2`。两个模块各做了校准测量、v2 下的准入与登记、`molink run` 200 步（pair 1.93 ms/步、DPA4 6.80 ms/步），改实例后拒跑（HI-PLG-007，点名 `pjrt_plugin` 和 `charge`）。

| 量（5090） | pair_mlp 最大 | DPA4 cubic | DPA4 md |
|---|---|---|---|
| 能量相对抖动 | 3.4e-8 | 2.7e-11 | 3.5e-11 |
| 力抖动（scaled） | 2.0e-6 | 6.3e-7 | 5.4e-7 |
| 力对差分，h = 1e-3 / 3e-3 nm | 9.6e-5 / 7.1e-5 | 6.0e-4 / **3.38e-4** | 1.9e-4 / 2.2e-4 |
| 平移 / 最小镜像 | 2.4e-8 | 2.2e-11 / 9.3e-12 | 1.9e-11 / 2.4e-11 |

- 5090 上 pair_mlp 的数值与 2080 Ti 几乎相同（模型内部用 FP64 计算）。
- DPA4 cubic 在 h = 3e-3 时为 3.38e-4，对 v2 的阈值 3e-2 只有 89 倍余量，低于 100 倍。按规矩另立 **`force_provider_gpu_v3`**：步长仍是 3e-3 nm（两张卡、两个模型合起来，这一档的最大值最小），阈值 4e-2，余量 118 倍，其余阈值不变。v2 文件保留，标为被取代。
- **代价**：力约 4% 的整体误差卡在限上；符号错、漏项（residual 约 2）照样拒。
- 四个登记都在 v3 下重新准入并通过运行前核对（`readmit.py`；kasuga01 与 fulda 各一份 `readmit_v3_*.log`）：

| | pair_mlp residual | DPA4 residual |
|---|---|---|
| kasuga01 | 7.1e-5 | 3.0e-4 |
| fulda | 7.1e-5 | 2.8e-4 |

- 受影响的测试 25 passed。

## 改动文件

HamiltonianIR（`physics/hamiltonianir/`）：
- `src/hamiltonianir/plugins/` 下的 `schema.py`、`static_checks.py`、`oracle.py`、`admission.py`、`registry.py`、`evaluation.py`、`__init__.py`；
- `src/hamiltonianir/importers/openmm_system.py`；
- `tolerance_policies/force_provider_gpu_v1.json`、`force_provider_gpu_v2.json`（新；oracle 用 v2）；
- `examples/plugins/harmonic_chain_force.py`（新）；
- `tests/unit/test_plugin_force_provider.py`（新）；
- `docs/adr/ADR-008-force-provider-admission.md`（新）、`docs/semantics.md` §7d。

改动前的源文件备份为各自旁边的 `*.bak_20261207`。

MOLINK：
- `molink/forces/admission.py`（新）：求值器工厂、`admission_config`、`admit`、`check_force_admission`。
- `molink/forces/__init__.py`：`attach()` 新增 `manifest_path` 和 `check_admission`。实例里有 `admission` 块时先核对。
- `molink/forces/entries/jax_mlp.py`：新增 `admission_files()`，登记跟踪 `model.pjrt`、`meta.json`、`model.mlir`、`compile_options.pb`、`cueq_plans.txt`。
- `molink/cli.py`：force_provider 路径在 attach 之前核对，结果写进 `run.json` 的 `admission`。
- `tests/test_forces_admission.py`、`tests/_fp_pair_entry.py`（新）。

本目录：
- `prep.py`：MD 侧 System、pdb、声明、实例；
- `calibrate.py`；
- `admit_run.py`、`driver.py`、`env.sh`；
- 登记目录 `registry/`；
- 运行输出 `run_admitted/`；
- 准入报告 `admission_report.json`。

## 复现

```bash
cd experiments/2026-12-07_h2_force_admission && source env.sh && export PYTHONPATH="$PYTHONPATH:$(pwd)"
$PY prep.py . && $PY calibrate.py instance.json $ROOT/molink/forces/manifests/jax_mlp.yaml calib.json
$PY admit_run.py instance.json $ROOT/molink/forces/manifests/jax_mlp.yaml
```

## 没做

- 运行时核对用的是 `admission` 块里登记过的 `system_xml`，不比对 driver 现场建的 System（与 H1 相同）。
- `energy_zero` 只声明、不验证。
