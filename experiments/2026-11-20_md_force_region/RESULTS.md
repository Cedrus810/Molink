# M-D 第一段第 1、2 步：KERNELCRAFT 力区域计划接进 MOLINKForce（2026-11-20）

设计稿 `docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md`（§3 设计、§4 施工）。
用户 2026-11-20：对"接口按 abi.module 做，先做第一段，可以吗？"答"可以"；"180 测试就完了"（GPU 冒烟改在 180 上做，Python 用 180 本地的 openmm_dev 副本，避开 NFS 导入慢）。

## 0. 改了什么 / 新增了什么

| 文件 | 内容 |
|---|---|
| `compiler/kernelcraft/backends/cuda/kc_api.h`、`kernels/executor.cu`、`kernels/kc_runtime.cu`、`binding_table.py` | 新增 `kc_exec_forces(slots, nslots, launches, n, stream)`：在给定 stream 上把发射表发射一遍，不循环、不对换槽、不同步 host。复用 `executor.cu` 原有的 op 分派。ABI 10 → 11，只新增，不改已有函数 |
| `compiler/kernelcraft/runtime/force_region.py`（新） | `export()`：完整编译流程（IR → 融合 → lowering）后，取 lower() 的 boot 力块 + energy_reduce，作为"力区域计划"；`globals_map` 把 bias 参数（distance 的 k / d0，contact 的 r0 / k / c0）绑定到 Context 全局参数；`write_module_plan()` 写成模块读的文本计划；`run()` 是 Python 侧的执行（测试用） |
| `compiler/kernelcraft/molink_module/kc_molink_module.cu`、`CMakeLists.txt`（新） | `libkernelcraft_module.so`：MOLINK C ABI 模块。create 读文本计划、分配槽、核对 n_atoms / periodic / 全局参数名；enqueue 依次做参数更新（按值写的小 kernel，或直接改发射记录）、float→double 坐标（同一个 kernel 按值写盒长）、`kc_exec_forces`、double→float 力（写满 3N）、能量 D2D。全程不同步 host；只支持正交盒 |
| `compiler/kernelcraft/tests/md/test_force_region.py`（新） | 力区域计划对原执行器 boot 力块、能量对逐算子之和、JSON 往返、融合后 kernel 数 |
| 本目录 `openmm_seam.py`、`run_180.sh` 等 | 真 OpenMM 对照冒烟 |

**与设计稿 §3.1 不同**：没有新增 `kind: force_region` 的 spec 形态。lower() 的 boot 表本来就是"在当前坐标上算一次力"的力块，直接复用它，frontend 不用改。

构建（181 只用 CPU，用户 2026-11-20 同意）：`build/kernelcraft-abi11/sm_{120,75}`（`/opt/cuda` nvcc 13.4）；`build/kc_module-dev/libkernelcraft_module.so`（openmm_dev nvcc，共享 cudart，75;86;89;120）。默认目录 `build/kernelcraft/` 还是 ABI 10，没动（见 §4）。

## 1. 第 1 步：力区域计划（KERNELCRAFT 内部）

- **fulda**（`runs/20261120T174550/`）：KERNELCRAFT 全套 302 项里，原有测试 295 passed、2 skipped，ABI 11 没有破坏任何原有功能。另外 5 个失败都是新测试用了错误的"逐位相同"判据。
  力用 double `atomicAdd` 累加，同一份计划连跑两次就差 3.6e-15 / 5.7e-14（力约 2e2，相对差 1e-16 量级），所以不可能逐位相同。
- 判据改用 KERNELCRAFT 已标定的 `tolerance/kernelcraft-v1/base.json` `template_vs_unfused_force`（最大分量相对 1e-10，依据见该文件）。
  另一处断言也错了：md64 每种 CV 只有 1 个，没有 batch 可融合，kernel 数本来就不会少，已改成"同种 CV 至少 2 个时才要求变少"。
- **180**（`runs_180/20261120T182152/`）：`test_force_region.py` **13 passed**。能量：不融合的计划与逐算子 GPU 能量之和在相对 1e-12 内；融合与不融合在相对 1e-12 内。

## 2. 第 2 步：真 OpenMM 对照（180，2080 Ti，CUDA mixed；`runs_180/20261120T182152/seam/`）

DHFR（23,558 原子，PME，正交盒）。group 1 = KERNELCRAFT 模块，8 个 distance + 8 个 contact，16 个 k 绑定成全局参数；group 2 = 同样的 CV 用 OpenMM `CustomBondForce` / `CustomCVForce` 写，全局参数同名。参照 = group 2 在 double 精度 Context 里的结果；噪声 = group 2 自身 mixed 与 double 之差。

| 计划 | 发射数 | kernel 数 |
|---|---|---|
| 不融合 | 18 | 42 |
| 融合（distance、contact 各一个 batch） | 4 | 6 |

| 情形 | 不融合：dE / 噪声，max dF / 噪声 | 融合：同左 |
|---|---|---|
| 初始 | 1.01, 0.97 | 1.01, 0.97 |
| Langevin 200 步后（原子已重排） | 0.77, 1.00 | 0.93, 1.00 |
| setParameter（kd0×3、kc0×0.25）之后 | 0.69, 1.00 | 0.84, 1.00 |
| 读 checkpoint 后 | 0.69, 1.00 | 0.84, 1.00 |
| 再跑 100 步 | **2.26**, 1.03 | 1.06, 1.07 |

- setParameter 下一次力评估就生效（两种计划都是）。
- 力的误差和 OpenMM 自身 mixed 精度的舍入一样大（比值 0.97–1.07）：模块拿到的是 float 坐标，误差主要来自坐标舍入，这和设计稿 §6 的预期一致。
- **判据问题（如实记录）**：
  - 第一版判据是逐分量相除，个别分量的噪声碰巧接近 0，比值到了 24–321，全判 FAIL（`runs_180/20261120T182007/`）。这个判据设计错了。
  - 第二版按最大值比、2 倍门槛（JAX DPA4 第 3 步用过的口径），10 行里 9 行 PASS。不过的那一行是能量：该构型上的噪声样本碰巧只有 5.2e-6（其他行是 1.3e-5 到 2.8e-5），|dE| 是 1.18e-5。用单个构型的一次差值当噪声，本身会抖。
  - 拟议的、有数学依据的判据是 float 坐标的一阶舍入上界：|dE| ≤ √3·δx·Σ‖F_i‖，δx = 2⁻²⁴·max|x|（模块拿到的坐标是 float，每个分量的舍入 ≤ 2⁻²⁴|x|；F 取参照的 CV 偏置力）。用户 2026-11-20 答"可以"，并要求"这之前把 旧的验收给换上去跑一下"。

### 2.1 fulda（5090）复测（Python 用 180 挂过来的 `/home/canna/.../openmm_dev`）

- 旧判据（能量 2 × 单构型 mixed−double 差）：`runs_fulda180/20261120T182617/`。test_force_region 13 passed；对照 10 行 9 PASS，不过的还是"不融合、再跑 100 步"这一行的能量（噪声样本 4.3e-7，|dE| 2.82e-6，比值 6.56）。两台机器都是这一行、都因为噪声样本碰巧偏小。
- **新判据（能量用一阶舍入上界，力仍是 2 × max|F_mixed − F_double|）**：`runs_fulda180/20261120T182948/`。**test_force_region 13 passed；对照 10 行全部 PASS（ALL PASS）**。

| 情形 | 不融合：\|dE\| / 上界，max dF / 噪声 | 融合：同左 |
|---|---|---|
| 初始 | 0.014, 0.97 | 0.014, 0.97 |
| Langevin 200 步后 | 0.001, 0.94 | 0.001, 0.95 |
| setParameter 之后（下一次力评估生效：PASS） | 0.000, 0.94 | 0.001, 0.95 |
| 读 checkpoint 后 | 0.000, 0.94 | 0.001, 0.95 |
| 再跑 100 步 | 0.006, 1.00 | 0.003, 1.02 |

（初始构型能量 5328、max|F| 3.1e3，是因为 d0 取初始距离 + 0.1 nm；动力学后回到 46 kJ/mol 左右。）

## 3. 第 3 步：计时（fulda RTX 5090，2026-11-20 18:56–18:57；`perf_runs/fulda_20261120T185605/`）

用户 2026-11-20：对第 3 步计划表答"你跑起来"，随后"直接 fulda冒烟"、"fulda跑"。180 先跑了一次 1 轮 × 200 步的冒烟（`perf_runs/kasuga_20261120T185522/`，只看流程能不能通，不当结论）。

脚本 `md_perf.py` / `run_perf_md.sh`。体系 DHFR mixed；每个 K 是 K/2 个 distance + K/2 个 contact，选法同第 2 步。10 轮 × 2000 步，预热 500，每轮打乱顺序，与 base 配对，95% bootstrap 区间（宽度都在 ±0.2 µs 以内）。
计时前核对：KERNELCRAFT 与 OpenMM 原生的 group 1 能量差 ≤ 2 × 一阶舍入上界，6 项都 OK（例：K=32 时 |dE| 1.1e-4，上界 0.577）。

**CV 区域每步附加成本**（base 0.1421 ms/步）：

| K | KERNELCRAFT 不融合 | KERNELCRAFT 融合 | OpenMM 原生（CustomBondForce + CustomCVForce） |
|---|---|---|---|
| 2 | +10.7 µs（4 次发射 / 7 kernel） | +10.1 µs（同左，没有可融合的） | **+5.3 µs** |
| 8 | +55.7 µs（10 / 22） | **+11.9 µs**（4 / 6） | +68.0 µs |
| 32 | +254.1 µs（34 / 82） | **+18.5 µs**（4 / 6） | +391.0 µs |

一次性成本：导出（Python 编译）0.14–0.66 s；建 Context 0.10–0.55 s（OpenMM 原生 K=32 最慢，0.55 s）；第一次力评估约 1 ms。导入 5.7 s（180 挂过来的环境）。

读法：
- 32 个 CV 时，融合计划的附加成本是不融合的 1/14、OpenMM 原生的 1/21。融合后发射次数不随 K 增长（都是 4 次、6 个 kernel），成本只缓慢上升（10.1 → 11.9 → 18.5 µs）。
- **负例**：2 个 CV 时 OpenMM 原生更便宜（5.3 对 10.1 µs）。KERNELCRAFT 这条路有约 10 µs 的固定开销：abi.module 的 gather / scatter（M-B 实测约 4.4 µs）、float↔double 两次转换、力清零、energy_reduce。2 个 CV 时这些固定开销占了大头。这与设计稿 §6 预计的"转换可能吃掉收益"相符：只在 CV 少时才吃掉。
- 这里比的是"同一 Context 里 CV 区域的附加成本"，不是整步编译收益（设计稿 §5、RFC §11）。

## 4. 没做
- 三斜盒（KERNELCRAFT 只支持正交盒，模块遇到三斜盒报错，没测这条报错路径）。
- KERNELCRAFT 的设备端错误标志（下标越界等）在模块里没人读：出错时不会报出来。

## 5. 遗留

- 默认的 `build/kernelcraft/sm_*` 还是 ABI 10，而 `binding_table.py` 已经要求 11，所以不设 `KERNELCRAFT_LIB_DIR` 时 KERNELCRAFT 测试会报"ABI 版本不符"。要么把默认目录重编到 ABI 11（181 只用 CPU，四个架构），要么在 commit 时一起处理。没有擅自覆盖默认目录。
