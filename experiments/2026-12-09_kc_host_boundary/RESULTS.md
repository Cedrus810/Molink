# KERNELCRAFT 宿主边界：三斜盒与设备错误回传（ABI 14）（2026-12-09）

用户 2026-12-09："好了我们继续 。。。"。做的是 `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §2 第 3 条"补宿主边界"：

- 模块只支持正交盒；三斜盒要对拍周期最小镜像和能量、力。
- 设备端错误状态要传回：覆盖算子失败输入，并测量正常路径的额外开销。

§4 里其余待办都要用户定，这一条不用，所以先做它。全程没跑 git，改动未提交。

## 结论

- **三斜盒能用了**：
  - 设备上的盒子由 3 个 double 改成 6 个：{ax, by, cz, bx, cx, cy}，即 OpenMM 约化形式。
  - `kc_min_image` 按 OpenMM 的次序先减 c、再减 b、最后减 a。
  - 在真 OpenMM 里与原生力对拍，初始、Langevin 200 步后、改盒后都 PASS（kasuga01 与 180 两台结果相同）。
  - 正交盒的结果与旧模块（ABI 13）逐位相同，能量和力都一样。
- **设备错误能传回了**：
  - 计划里某个 distance 的原子下标超出体系时，新模块的提交前检查在第 1 次评估之后就拦下，之后每次评估都报错。
  - 旧模块 3 次评估都返回少了一项的能量（差 −4.148 kJ/mol），没有任何提示，提交前检查照样放行。
- **正常路径开销**：180（空闲）上 64 原子的最坏情形，每步 103.8 → 104.9 µs（+1.1 µs，约 1%）。
  - 第一版每步做一次 4 字节 D2H 拷贝，在 kasuga01 上要多约 10 µs/步（各进程最低值 72 → 82 µs），后来改掉了，见"做法"。
- KERNELCRAFT 整套：**374 passed、2 skipped**（12-08 是 359；新增 15 个三斜盒测试）。

## 做法

### 三斜盒（KERNELCRAFT ABI 13 → 14）

- `backends/cuda/kernels/common.cuh`：
  - `kc_min_image` 改为约化三斜形式。
  - 正交盒时 bx、cx、cy 都是 0，每个分量只减自己那一项，算式与 ABI 13 相同。
- `binding_table.py`：
  - `ABI_VERSION = 14`。
  - 新增 `BOX_DOUBLES = 6`、`pack_box(box)`：接受 3 个边长、3×3 约化盒向量或已打包的 6 个数。
  - a_y、a_z、b_z 不为 0 时报错，因为这种盒子装不进 6 个数。
- `kc_runtime.cu`：`kc_abi_version` 改为 14。`kc_api.h` 的 box 说明随之更新。
- Python 侧原来按 3 个数写 box 的地方都改用 `pack_box`：
  - `runtime/executor.py`：`static:box` 槽由 24 字节改为 48 字节；
  - `runtime/force_region.py`：`set_inputs`；
  - `verification/cross_check.py`；
  - `tests/kernels/test_templates.py`。
- 参照实现：
  - `operators/oracle/geometry.py`：`displacement` 接受 3×3 或 6 个数，3 个边长时照旧；
  - `verification/openmm_oracle.py`：用三斜盒向量建 System。
- 模块 `molink_module/kc_molink_module.cu`：
  - 从 OpenMM 的 `box[9]` 取 6 个数写进设备 box。a_y、a_z、b_z 非 0 时报 UNSUPPORTED，OpenMM 给的盒子总是约化形式，不会触发。
  - ABI 13 及以前写的计划里 box 槽只有 24 字节（或是视图），模块会另配一块 48 字节，旧计划照常可用。
- spec 层（`system.box`、前端 P107 的 cutoff 检查）仍是 3 个边长。三斜盒是运行期输入：模块从 OpenMM 拿，`force_region.run` / `set_inputs` 由调用方传。

### 设备错误回传

- KERNELCRAFT 的 kernel 遇到越界下标时，会在设备守卫标志里置位（`kc_flag`，`KC_ERR_INDEX`）。
  - 原来只有 `kc_sync()` 读这个标志。
  - 模块走的 `kc_exec_forces` 从不同步，所以模块里出了错**从来不报**。
- `kc_runtime.cu` 新增 `kc_err_host_mapped()`：
  - 守卫标志改放映射的 pinned 主机内存，kernel 置位时直接写主机内存，host 直接读，正常路径没有拷贝；
  - 只有模块用它，`libkernelcraft_v0` 的 `kc_sync` 路径不变。
- 模块：
  - 每次 enqueue 开头看一眼标志（不同步 host），非 0 就返回 `MOLINK_ERR_DEVICE`，带说明文字。
  - 标志不清零：出过一次错，之后每次都报，提交前检查也一直不通过。
    - 第一版报出后就清零，结果下一次评估悄悄返回了错的能量，提交前检查也放行了（`k01_20261209T055241/deverr_abi14.log`），所以改成不清零。
  - 每次 enqueue 在力块之后记一个 event。
  - 新导出 `molink_kc_check_device_error(msg, n)`：同步每个实例的 event 再看标志，返回出错的实例数。和 jax_mlp 的 `molink_jax_mlp_check_overflow` 是同一个模式。
  - 标志是进程级的：没有别的活实例时，新建实例会清零，免得已销毁的出错实例留下的标志误伤新实例。
  - 一个进程里有多个 KERNELCRAFT 模块实例时，分不出是哪个出的错，所有实例都会报。
- `runtime/force_region.py` 新增 `register_commit_check(module_path)`：
  - 把上面的导出函数登记进 `molink.runtime.commit_checks`，SegmentRunner 和 `molink run` 在写输出、写 checkpoint 之前都会调用；
  - 旧模块没有这个函数时，只提示一次 NOTE，照旧运行。
  - 注意：KERNELCRAFT 模块目前没有 `molink.forces` entry，用户自己建 `MOLINKForce` 时要自己调用这个函数。

### 正常路径开销的第一版

第一版照 jax_mlp 的做法，每步 `cudaMemcpyAsync` 把 4 字节标志拷回 pinned 内存，再记 event。

在 kasuga01（CPU 负载 60–80）上：

- 旧模块各进程最低值 71.9–72.4 µs/步，新模块 82.1–82.4 µs/步（`timing_20261209T055627`）。
- 推测原因：同一 stream 上，后面的 kernel 要等这次 D2H 拷贝做完。

改成映射内存之后（`timing_20261209T055952`）：

- 新模块最低值降到 73.0–73.2 µs/步。
- 那台机器负载太高，各轮在 72–175 µs 之间波动，所以正式数字取 180 的。

## 正确性（`module_check.py`）

在 OpenMM 里，group 1 是 `MOLINKForce` 加 KERNELCRAFT 计划，group 2 是用原生力写的同样各项，两组都开 PBC。

- 原生力：HarmonicBondForce、NonbondedForce（截断、无色散校正、无 switching）、CustomBondForce、CustomCVForce、CustomTorsionForce。
- 体系：md64，加键、LJ（cutoff 0.95）、4 个 distance、2 个 contact（两组不重叠）、PTP1B C2 形状的 20 个二面角偏置。
- 有 11 个原子整体平移了整数个格矢，让各项跨盒。
- 计划是融合的，并打开 `torsion_cse`。

判据沿用 M-D 第一段（`experiments/2026-11-20_md_force_region/openmm_seam.py`，用户 2026-11-20 同意）：

- 力：max|dF| ≤ 2 × group 2 自己 mixed 与 double 之差。
- 能量：|dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F‖。

三斜盒：a = (2.2, 0, 0)，b = (0.7, 2.1, 0)，c = (−0.8, 0.6, 2.0)。之后改成 a = (2.3, 0, 0)，b = (−0.9, 2.15, 0)，c = (0.5, −0.7, 2.05)。

| 情形 | ABI 14 模块 | ABI 13 模块 |
|---|---|---|
| 三斜盒，初始 | PASS（能量比 0.004，力比 0.25） | create 后第一次评估就报"只支持正交盒" |
| 三斜盒，Langevin 200 步后 | PASS（0.008，0.42） | — |
| 改盒后（`setPeriodicBoxVectors`） | PASS（0.034，0.75） | — |
| 正交盒（同一组盒长），初始、200 步后 | PASS，PASS | PASS，PASS；能量 420.6301650166451 与力和新模块逐位相同 |
| 计划里 distance 的 j 改成 69（体系 64 个原子） | 第 1 次评估返回少一项的能量；随后 `molink_kc_check_device_error` 返回 1，`commit_checks.run()` 报错不提交；第 2、3 次评估都报 `MOLINK_ERR_DEVICE`："KERNELCRAFT device guard flag set (code 4, an operator read an atom/group index outside the System) …" | 3 次评估都返回 416.482（原生 420.631，差 −4.148）；提交前检查放行 |

表中比值是 |dE|/上界、max|dF|/噪声。

- kasuga01（有 primary-context shim，`k01_20261209T055907/`）与 180（没有 shim，`s180_20261209T060203/`）的数字完全相同。
- 180 那次说明：不用 shim 时，模块在 OpenMM 的 context 里运行正常；Python 端在 OpenMM 调用之外做提交前检查也正常。
- `k01_20261209T055500/` 是同样的检查，但用的是第一版模块（每步拷贝、标志不清零）。
- `k01_20261209T055241/` 作废：
  - rect 那组的坐标是按三斜格矢平移的，换成正交盒后原子重叠，200 步后体系炸掉，新旧模块数字相同、都判 FAIL；
  - deverr 那组用的是第一版"报出后清零"的模块。

## 正常路径开销（`timing.py`，`timing180_20261209T060232/`）

- 设置：
  - 180 的 2080 Ti，负载 0.3，openmm_dev 本地副本，CUDA mixed。
  - 64 原子，只有 `MOLINKForce` 一个力，计划融合，`torsion_cse` 关闭（默认）。这个体系每步几乎全是发射开销，最容易看出额外开销。
  - 每个进程只测一个模块：预热 500 步，9 轮 × 2000 步。新旧模块各 3 个进程，交替运行。
- 各进程中位数（µs/步）：

  | 模块 | 进程 1 | 进程 2 | 进程 3 |
  |---|---|---|---|
  | ABI 13 | 103.77 | 103.93 | 103.07 |
  | ABI 14 | 104.91 | 105.27 | 104.63 |

- 每对差 +1.1 到 +1.6 µs/步，进程内各轮波动在 2 µs 以内。
- 差的来源没有拆开：每步多一次 `cudaEventRecord`，另外最小镜像在正交盒时也多做了几次乘零。
- 按 PTP1B C2 每步约 600 µs 算，占 0.2% 左右（没有在 PTP1B 上实测）。

## 构建（kasuga01，只编，不改环境）

配置与 abi13 相同（`build.sh`），ABI 10–13 的目录都没动：

- `build/kernelcraft-abi14/sm_{75,86,120}`：`/opt/cuda` 的 nvcc；
- `build/kc_module-abi14`：openmm_dev 的 nvcc 加 conda 编译器，导出 `molink_kc_check_device_error`。

`build.status`、`build2.status`、`build3.status` 依次对应：第一版（每步拷贝，报出后清零）、标志不清零、映射内存（最终版）。

## 改动文件

`compiler/kernelcraft/` 下，改前备份为各文件旁的 `.bak_20261209`：

- `backends/cuda/kernels/common.cuh`
- `backends/cuda/kernels/kc_runtime.cu`
- `backends/cuda/kc_api.h`
- `backends/cuda/binding_table.py`
- `runtime/executor.py`
- `runtime/force_region.py`
- `operators/oracle/geometry.py`
- `verification/cross_check.py`
- `verification/openmm_oracle.py`
- `molink_module/kc_molink_module.cu`
- `tests/kernels/test_templates.py`

新增 `tests/md/test_triclinic.py`，15 个测试：

- `pack_box`；
- 参照实现：3 个边长与 3×3 对角矩阵逐位相同、格矢平移不变、对 OpenMM Reference（键、LJ、distance）；
- 单算子 GPU 对参照实现（4 种）；
- 力区域计划（不融合、融合、融合加共享二面角）对参照实现。并核对这个用例确实依赖三斜项：只取对角时能量明显不同；
- 计划的格矢平移不变；
- 正交盒按 3×3 传入时能量逐位相同。

判据都沿用已有测试：

- 单算子对参照实现：相对 1e-10，同 `test_kernels.py`；
- 计划对参照实现：能量 1e-12、力 1e-10，同 `test_torsion.py`。

## 没做 / 注意

- 现有作业引用的旧模块（`kc_module-abi12`、`kc_module-abi13`）没有替换。旧模块碰到三斜盒照旧报错，碰到设备错误照旧不报。
- fulda 没有编：5090 是 sm_120，`kernelcraft-abi14/sm_120` 和模块的 120 架构已经编进去了，但没在 5090 上跑过。
- spec 层仍只接受 3 个边长：
  - `kernelcraft` 自己的 velocity Verlet 执行器（`executor.run`）只能跑正交盒；
  - 前端 P107 的 cutoff 检查也按 3 个边长算。
  - 三斜盒只在模块和 `force_region` 的运行期输入里支持。
- `docs/PAPER_DRAFT_v5.md` 第 472 行"host seam 三斜盒、设备错误标志上报"那句没改（论文稿，等用户定）。
