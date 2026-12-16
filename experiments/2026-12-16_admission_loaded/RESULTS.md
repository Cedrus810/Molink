# 模块准入与部署：P1.4（2026-12-16）

用户 2026-12-16："自己顺着补代码去"（底座计划 P1.4：H2 加入对能量常数平移不敏感的能量差检查；记录实际加载库、ABI 和设备；
用错误构建与 JAX 容量溢出验证拦截）。

## 1. H2 与能量常数无关的检查：`force_provider_gpu_v4`

**问题**：v3 的重复性、平移、最小镜像三项都按 |dE| / max(|E|, 1) 计。DPA4 的绝对能量约 -2.05e7 kJ/mol，
相对容差 5e-6 实际放过最多约 102 kJ/mol 的能量偏差。

**做法**（`physics/hamiltonianir`，改前备份 `.bak_20261216`）：

- 新策略 `tolerance_policies/force_provider_gpu_v4.json` = v3 加三项与能量常数无关的检查：
  - 指标：力等效能量差 1.5·|dE| / (h·max(max|F|, 1))，h 是 FD 步长 0.003 nm；
  - 限值：就是已标定的 FD 阈值 0.04，**没有新常数**；
  - 依据：能量误差 ε 进入五点差分（权重 8、8、1、1，除以 12h），会使梯度最多偏 1.5ε/h。
  - 对 DPA4，相当于把容许的能量差从约 102 kJ/mol 收到 0.39–1.19 kJ/mol。
  - v3 原有的三项相对检查保留。
- `plugins/oracle.py`：新增 `determinism_energy_offset_free`、`translation_invariance_offset_free`、
  `minimum_image_invariance_offset_free`；GPU 精度的默认策略改为 v4。
- 用 v3 的标定数据重算新指标（12-07 两个模型、两张卡、两种构型）：最大 7.3e-5，比限值 0.04 低约 550 倍，不比噪声紧。
- 单元测试（`tests/unit/test_plugin_force_provider.py`）：示例求值器加 `offset`、`offset_noise`、`offset_drift`。
  - 能量加 1e8 kJ/mol 的常数时，干净的模块照常准入；
  - 0.05 kJ/mol 级的重复求值扰动：v3 的相对检查放过，新检查拦下；
  - 外场漂移（力也带上，FD 查不出）：只有新的平移检查拦下。
  - HamiltonianIR 全量 **293 passed**。
- **重新准入**：kasuga01，策略 ID 是登记的 blocking 字段，所以必须重新准入。
  旧登记先备份到 `experiments/2026-12-07_h2_force_admission/registry_v3_20261216/`。
  - pair_mlp：admitted，FD residual 7.1e-5，新三项 1.4e-5–4.2e-5；
  - DPA4：admitted，FD residual 3.5e-4，新三项 3.1e-6–1.5e-5。
  - 日志 `readmit_v4_*.log`。fulda 上的两份登记还没按 v4 重新准入。

## 2. 记录实际加载了什么

- `molink/forces/loaded.py`（新）：`loaded_identity(context)` 记录：
  - 平台及其属性（DeviceName、DeviceIndex、Precision……）、OpenMM 版本、插件目录、molinkforce 绑定路径；
  - System 里每个 MOLINKForce 的后端，以及各模块实际加载的库：路径、大小、mtime，
    还有库里有没有 `molink_jax_mlp_check_overflow` / `molink_kc_check_device_error(_tag)` / `molink_module_create_error`。
  - `diff_loaded` 比较库、大小、导出、平台、设备、精度。mtime 不比，因为重编译同一份源码也会变。
- 准入（`molink/forces/admission.py`，备份 `.bak_20261216`）：求值器 Context 的加载记录写进报告 `measured.loaded`，
  登记里属于 recorded 类。
- `molink run`：把记录写进 run.json `loaded`。准入过的运行再与准入时的记录比对，有差异就打 WARNING，
  并写进 `loaded_diff_vs_admission`。jax_mlp 模块库没有溢出检查导出时也打 WARNING。
  是否拦截仍由登记的 blocking 字段决定，用户 11-18 定的"不 hash、逐字段"不变。
- **另修**：Context 建好后、写任何输出之前，先做一次能量和力求值（新开与续跑都做；续跑时放在截断 csv 之前）。
  修前，模块在第一次评估就出错时（例如在 `setVelocitiesToTemperature` 里）直接抛 traceback。

## 3. 拦截验证（kasuga01 2080 Ti，`run_k01.sh`，`k01_20261216T112412/`）

| 情形 | 结果 |
|---|---|
| A：12-07 登记的 pair_mlp（模块库 12-03 编，没有溢出检查），按 v4 重新准入后 molink run 200 步 | 准入通过，报告带 loaded；运行 rc 0，打出"没有 molink_jax_mlp_check_overflow"的 WARNING；run.json 记下库、导出 False、设备 RTX 2080 Ti；与准入时的记录无差 |
| B：同一实例只把 module 换成 12-08 的库（另一份构建） | 拒跑，rc 2：`HI-PLG-007: plugin 'pair_mlp_cubic' changed since its admission` |
| C：容量过小的导出（12-08 的 pair_cap20000）按同一声明准入（临时登记目录） | **rejected**：HI-PLG-005，oracle 求值时报 `neighbor pairs exceeded the exported capacity` |
| D：kernelcraft_region 指向 ABI 13 的旧模块构建 | rc 1：`cannot set the initial state (first force evaluation of the module failed): … kc_exec_forces: 未知 op 码; nothing was written`，输出目录为空 |
| E：kernelcraft_region 正确构建（ABI 15） | rc 0；run.json loaded 记下库与导出（device_error、device_error_tag、create_error 为 True），以及设备 |

- 第一次运行（`k01_20261216T112145/`）时 D 打出的是 Python traceback，加了首次求值诊断后重跑才是上表的结果。
- MOLINK 全量 **295 passed**。

## 后续（同日）

下面三项已在 `experiments/2026-12-16_build_unify/RESULTS.md` 做完：
- fulda 的 v4 重新准入；
- pair_mlp 实例换成带溢出检查的统一构建；
- KERNELCRAFT 模块在 create 时核对 op。

## 没做（写这一节时）

- 12-07 登记的 pair_mlp 实例用的仍是不带溢出检查的旧库，没有替换。换库要改实例并重新准入，是否换由用户定。
- KERNELCRAFT 模块不在 create 时检查计划要求的 ABI（旧构建只能在第一次评估时报错），这次没改模块的计划格式。
- fulda 的 v4 重新准入。
