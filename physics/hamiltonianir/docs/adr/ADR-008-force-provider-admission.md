# ADR-008: 力模块（force_provider）准入（H2）

状态：**已接受**（2026-12-07，Claude 起草，kasuga 窗口 molink-49；用户看过"要你定的三点"（整体方案、mixed/single 另立按实测校准的容差、首例 pair_mlp 第二例 DPA4）后答："可以做起来"）。起因：用户 2026-12-07 对"建议下一步做 H2"答"可以做起来"。施工依据 `/home/ruigengji/molink/docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §3；论文 `TODO[H2]`。影响：`docs/semantics.md` §5、§7c；MOLINK `molink/forces/`、`molink/cli.py`。

## 背景

H1 已经走通 observable 的准入闭环（ADR-006、ADR-007，JAXPBSA）：登记 → 运行 → 退出 → 退出后拒跑。力模块目前的接入方式是 `molink run` 校验 manifest 后直接 `molink.forces.attach`，没有声明，运行前也不核对。

ADR-004 的 `energy_term` 用不上，原因有三：
- 它的 callable 契约是 Python 函数 `fn(positions, box, params, lambdas)`，而 force_provider 交出来的是 OpenMM Force（DeepmdForce、MOLINKForce/JaxForce），只能在 Context 里求值；
- 它的 oracle 阈值（`plugin_oracle_v1`：力对有限差分 1e-6、确定性逐位相同）是在 float64 的 demo 插件上校准的，GPU 上 mixed/single 精度的 ML 力达不到；
- 它没有 `config`，绑定不到实际加载的模型文件。

## 决策（草稿）

1. **新声明类别 `force_provider`**（schema 0.3，frozen pydantic，extra=forbid）。字段：
   - `name`；`entry_point`：求值器工厂，见第 3 条；
   - `builder`：必须与 manifest 的 `adapter.options.builder` 相同；
   - `config`：交给求值器的对象，包括 manifest 路径、实例配置（模型文件等）、平台与精度。身份规则照 ADR-007：文件记 `{path, size}`，变了阻断；修改时间只记录；
   - 单位：固定为 kJ/mol、kJ/mol/nm、nm，静态检查与 manifest 的 `physics` 块一致；
   - `periodic`（bool）：静态检查与体系边界类型一致；
   - `precision` ∈ {double, mixed, single}：决定 oracle 用哪份容差策略（第 4 条）；
   - `role_in_hamiltonian`、`energy_channel`、`displaces_terms`：沿用 ADR-004。**附加项还是替换项**由 `displaces_terms` 表达：空 = 附加在既有项之上；非空 = 替换列出的既有项。静态检查要求列出的项在体系里存在，静电项仍走 HI-PLG-003 的"只算一次"审计；
   - `energy_zero` ∈ {`interaction_only`, `includes_reference_energies`, `arbitrary`}，加一句 `energy_zero_note`。只是声明，oracle 验证不了；但它属于阻断类身份，改了要重新准入。
2. **准入仍是三段**：schema（HI-PLG-001）→ 静态检查（不执行代码）→ 黑盒 oracle。拒绝是一等结果，错误码沿用 HI-PLG-001…008，不新增。
3. **oracle 不进 OpenMM**：HamiltonianIR 侧只认工厂契约 `build(config) -> fn(positions_nm (N,3), box_nm (3,3) | None) -> (energy_kJmol, forces (N,3))`，输入输出都是全体系。MOLINK 提供工厂 `molink.forces.admission:evaluator`：用实例里的真实 builder 建只含该模块 Force 的 System，在声明的平台与精度上建 Context 求值。被检查的就是实际运行时加载的那个 Force。
4. **容差按精度分策略**：
   - `precision = double`：沿用 `plugin_oracle_v1` 原样，即确定性逐位相同、力对五点差分 1e-6、平移与最小镜像 1e-10；
   - `precision = mixed/single`：新策略 `force_provider_gpu_v1`。确定性检查改为"重复求值的差不超过实测噪声上限"；力对差分、平移不变的阈值从首例实测校准，记录测量条件和余量。**数值等实测后再填，不预设。**
5. **MOLINK 运行入口**：`molink run` 的 force_provider 路径，在实例配置写了 `admission` 块时，`attach` 之前先调 `check`；没登记、身份变了 → HI-PLG-007，已退出 → HI-PLG-008，都拒跑。没写 `admission` 块就照常运行，`run.json` 标 `not_admitted`。这条与 H1 的选择 A 相同（用户 2026-11-18：查登记是可选的）。Python 入口 `molink.forces.attach` 加同样的可选参数。
6. **首例**：`jax_mlp`（pair_mlp 导出物），在 kasuga01 2080 Ti 上做。同一模型分别导出 FP64 和 FP32 两份：FP64 走 `plugin_oracle_v1`；FP32 用来校准 `force_provider_gpu_v1`。第二例是 DPA4（DeepmdForce，openmm_dpa4c 环境）。

## 不做

- 运行中的持续监控：准入只在启动前核对一次（"就查一次"，ADR-007 背景）。
- 多个力模块之间的互审：仍只审"插件对体系既有项"。
- `energy_zero` 的数值验证：需要参照能量，按模型分别处理。

## 用户确认（2026-12-07）

以下三点用户一并答"可以做起来"：

1. 整体方案（新声明类别 `force_provider`，加上 MOLINK 侧的求值器）。
2. 第 4 条：mixed/single 精度另立一份容差策略，阈值按实测校准；而不是要求所有力模块都在 double 精度下准入。
3. 第 6 条：首例用 pair_mlp，第二例用 DPA4。

## 实施记录（2026-12-07）

- **与第 6 条的出入**：jax_mlp 模块的 ABI 规定位置输入、力输出都是 float32，能量是 float64（`molink/jaxmlp/export.py` 的 signature）。所以模型内部即使用 float64 计算，整体仍是混合精度。首例 pair_mlp 按实际情况声明 `precision: mixed`，"FP64 导出走 `plugin_oracle_v1`"这一半不成立。`plugin_oracle_v1` 这条路径由 MOLINK 测试里的 Reference 平台 CustomBondForce 和 HamiltonianIR 的 numpy 示例覆盖。
- **体系导入（ADR-005 的扩展）**：`from_openmm` / `import_openmm_system` 新增参数 `periodic`。周期体系只在没有能量项时导入：所有力要么属于可忽略的力，要么是参数全为零的 NonbondedForce（ML 模块为了用 OpenMM 的邻居表而带的那种）；盒子必须是正交的。`periodic=True` 用来声明不含任何力的 System 是周期的，因为 OpenMM 只能通过力来判断 PBC。带能量项的周期体系照旧拒绝（HI-CAP-001）。
- **`force_provider_gpu_v1` 的校准**：pair_mlp，cubic 和 md 两个构型，kasuga01 2080 Ti，CUDA mixed。每项阈值都不低于实测最大值的 100 倍；有限差分步长取 1e-3 nm，在 1e-4…3e-3 四档里，这一档在两个构型上的 residual 都较小。数值和对照见 `tolerance_policies/force_provider_gpu_v1.json`，证据在 `/home/ruigengji/molink/experiments/2026-12-07_h2_force_admission/`。按这套阈值，力的整体误差约为 max|F| 的 1% 时正好落在限上；符号错、漏项（residual 约 2）会被拒绝。
- **代码**：HamiltonianIR 侧改了 `plugins/schema.py`（`ForceProviderDoc`）、`static_checks.py`（`run_force_static_checks`）、`oracle.py`（`run_force_oracle_checks`、`force_policy`）、`admission.py`（`admit_force_provider`、`tolerance_policy_id`）、`registry.py`（`check` 按精度取策略）、`evaluation.py`（拒绝求值 force_provider）、`importers/openmm_system.py`；新增 `examples/plugins/harmonic_chain_force.py` 和 `tests/unit/test_plugin_force_provider.py`。MOLINK 侧见 `/home/ruigengji/molink/experiments/2026-12-07_h2_force_admission/RESULTS.md`。
- **第二例 DPA4 与 `force_provider_gpu_v2`（2026-12-07 晚，用户："好的 继续做"）**：DPA4（DeepmdForce，fp32）准入通过。DPA4 在 h = 1e-3 nm 下的力对差分 residual 达到 6.9e-4，对 v1 的阈值只有 14 倍余量，所以另立 v2：步长 3e-3 nm、阈值 3e-2，余量 107 倍，其余阈值不变。v1 文件保留并标为被取代；pair_mlp 在 v2 下重新准入，登记历史保留 v1 那条。代价：力约 1% 的整体误差在 v2 下查不出，约 3% 时卡在限上。另外，能量类检查用相对 |E| 的量，对能量里含参考能的模块（DPA4 |E| 约 2e7 kJ/mol）换算成绝对值偏松（约 100 kJ/mol），要收紧得另做决定。
- **5090 与 `force_provider_gpu_v3`（2026-12-07 晚，用户："fulda 跑一下啊？"）**：两例在 fulda RTX 5090（sm_120 产物）上都准入通过。DPA4 cubic 在 h = 3e-3 时的力对差分 residual 为 3.38e-4，对 v2 只有 89 倍余量，所以另立 v3：阈值 4e-2，余量 118 倍，步长不变。v2 保留并标为被取代；两台机器上的四个登记都在 v3 下重新准入。按 v3，力约 4% 的整体误差卡在限上。
