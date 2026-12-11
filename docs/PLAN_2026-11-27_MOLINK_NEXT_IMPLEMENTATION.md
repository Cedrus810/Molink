# MOLINK 下一阶段施工交接

2026-11-27 起草，2026-11-30 同步进度（JST）。工作区 `/home/ruigengji/molink`。

这次交付两件事：

- **A**：在一个真实 OpenMM 作业里，把已有的 `JaxForce`（`pair_mlp`）和 KERNELCRAFT bias 组合起来，做成可复现的示例。
- **B**：给自有 JAX 等变模型接入 NVIDIA cuEquivariance 算子。先验证一个算子能从导出一路走到 OpenMM 进程内执行。

A、B 互不依赖，可以分开施工。PTP1B 继续作为 openmm-ES 的应用案例，不在本计划里。

## 进度（2026-11-30）

整体顺序及 runtime 恢复缺陷见 [11 月 30 日交接](HANDOFF_2026-11-30.md)。下文保留 A、B 的施工步骤和原始验收口径。

- **A：A0–A4 已做**，结果和结论见 [`experiments/2026-11-27_jax_kc_combo/RESULTS.md`](../experiments/2026-11-27_jax_kc_combo/RESULTS.md) 开头的结论表。
  - A0–A3 由另一窗口在 180 上完成。用户 2026-11-27："好了A 给你干完了"。
  - A4 由 molink-44 在 fulda 上完成。用户 2026-11-27："跑一下"；补测时答"可以"。
  - 32 个 CV 时：不融合约 +218 µs/步，原生约 +190 µs/步。融合计划的开销量不出，落在 Context 间固定差 ±20–40 µs 以内。2、8 个 CV 时三种做法谁快量不出。
- **A 待用户定**：
  - A2 有两处判据门槛在初始构型退化为 0，要不要加舍入底；
  - A3 续跑判据的单样本噪声问题怎么处理；
  - 要不要做"同一个 Context 里切换 bias"的计时。
- **A 收尾**：用户 2026-11-27："你可以写A的 commit  然后 A 整体修好了 明天开B"。commit 草稿 `.commit_drafts/2026-11-27_2000_a_jax_kc_combo.md`。上面三件待定的事用户没有逐条答，仍记作待定。
- **B：B0–B2 全部通过（含 B2-2 导出器、B2-5 正式路径，2026-12-03），当前走 H1。B3 已起步（2026-12-04）：MACE-OFF24 medium 整模在 OpenMM 里跑通，两臂对拍通过，2080 Ti 冒烟计时 cueq 6.61 / naive 38.31 ms/步，nsys 已确认 cue kernel；2026-12-04 fulda 5090 A4 计时：cueq 1.914、纯 JAX 6.575、openmm-ml+mace-torch 26.80 ms/步（比值 3.44 / 14.0），见 `experiments/2026-12-04_mace_fulda/RESULTS.md`。** B2-5：cueq 探针模型经正式导出器、jaxc、`JaxForce` 在 openmm_dev 的 OpenMM 进程里运行（不 import jax）；边表取自 OpenMM 邻居表，单点和 500 步闭环共 7 帧满足 B1 判据；负对照报错清楚；pair_mlp、DPA4 导出逐字节不变，运行期回归通过。见 RESULTS.md 的 B2-2/B2-5 节。以下为此前进度： 11 月 27 日已排在 A 后面。2026-12-03 在 180 上用单 plan `uniform_1d` 探针测得：两个独立导出进程与无 Python/JAX 的 C 回放进程均返回 handle `0`，录制参数逐项相同，C 回放耗时约 0.60–0.65 s。B1 在 kasuga01（2080 Ti，用户确认替代 180）上完成两档容量 `15837/46665` 的 naive FP64、naive FP32、uniform_1d FP32 对拍：前向、VJP、力、等变性、有限差分和 lowering 全部通过。B2-1 证明 naive32 前向/VJP 无 custom_call，cueq32 前向/VJP 各恰好一个 `uniform_1d_cuda`（handle 0/1）。B2-3 在实验副本 `pjrt_probe/` 中完成 C++ plan 回放、handler 注册和 PJRT 编译，前向/VJP 均生成 `.pjrt`（58408/74533 bytes，sm_75，PJRT 0.114），四个负对照全部按预期失败。B2-4 在干净 C++ 进程中通过 abi.module 反序列化并执行 donation 兼容模型：能量误差 1.755e-7、力误差 1.256e-7，噪声 0 / 4.098e-8，错 plan 路径按预期拒绝；harness 与模块无 JAX/Python 共享库依赖。结果见 [`experiments/2026-12-03_cueq_probe/RESULTS.md`](../experiments/2026-12-03_cueq_probe/RESULTS.md)。下一验收点为 B2-2 导出器与 B2-5 正式路径接入；接入前先把改动清单交用户确认。实验环境和整模输入见 B0、B3。
- **本文原稿两处毛病**：
  - A0.1 的 K 定义：原写"K 个 distance + K 个 contact"，与 DHFR 计时的 K（CV 总数）不是一回事。A4 已改用 DHFR 的定义，下面正文已改。
  - d0、c0 取初始值：结果是初始构型上 bias 力为 0，一阶舍入界退化为 0（A2）。A4 改在 MD 后构型上核对。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 | 施工步骤、验收判据、停止条件 |
| `experiments/2026-11-25_jaxmlp_base/RESULTS.md` §3、§6 | A 直接复用这里的 `pair_mlp` 导出、`molink run` 入口和 water306 driver，判据也从这里来 |
| `experiments/2026-11-20_md_force_region/RESULTS.md` §2、§3 | A 的 bias 计划导出、对 OpenMM 原生的判据，以及计时协议 |

B 开工前另读 `molink/jaxmlp/export.py`、`sdk/examples/jax_probe/pjrt_util.h` 和 `jaxc.cpp`、`sdk/modules/jax_mlp/jax_mlp_module.cpp` 的 create 段。

## 开工基线（2026-11-27 当场核对过的部分标"已核"）

| 路径 | 已有证据 | 从哪里接 |
|---|---|---|
| JAX 力模块 | `pair_mlp` 和 DPA4 共用一套导出工具和运行模块。在 180（2080 Ti）上：<br>• `pair_mlp` 的 GPU 误差全部来自 float32 坐标；<br>• 3 个 Context 的能量只差 1e-13；<br>• 500 步闭环 1.22 ms/步（开 shim）。<br>在 5090 上，306 原子 DPA4 同协议计时：JAX 全容量 14.34、压实 5.12、DeepmdForce 5.05 ms/步 | [JAX 底座结果](../experiments/2026-11-25_jaxmlp_base/RESULTS.md) §3、§6、§8；[5090 对照](../experiments/2026-11-25_jaxmlp_fulda/RESULTS.md) |
| `molink run` 入口 | `force_provider` + `openmm_force`：<br>• driver 给出不含模块力的 System；<br>• manifest `molink/forces/manifests/jax_mlp.yaml` 的 builder 把 `JaxForce` 加进去；<br>• 每 `report_interval` 写 checkpoint，同一 `--out` 再跑就续跑；<br>• `energies.csv` 只记模块所在那一个 force group 的能量（已核，`molink/cli.py:398`） | water306 driver：`experiments/2026-11-19_dpa4_molink_run/water306_driver.py`。内容：306 原子水，立方盒 1.5 nm，Verlet 0.5 fs，mixed，无 NonbondedForce |
| `pair_mlp` 导出物 | `experiments/2026-11-25_jaxmlp_base/pair_cubic/`：<br>• 周期，容量 46665，不压实；<br>• `.pjrt` 是在 2080 Ti（sm_75）上用 jaxc 编的（已核，`model.pjrt.json`）。<br>上 5090 要先用 jaxc 重编 | 同上 |
| KERNELCRAFT | DHFR 真 OpenMM 对照：<br>• 融合、不融合、原生三方都做过；<br>• 改参数、读 checkpoint 也都验过；<br>• KERNELCRAFT 模块与 ost_geom_bias 挂在同一个 Force 上，结果逐位相同。<br>现行 ABI 12：库 `build/kernelcraft-abi12`（设 `KERNELCRAFT_LIB_DIR`），模块 `build/kc_module-abi12/libkernelcraft_module.so`（已核，目录存在）。<br>只支持正交盒 | [宿主内力区域](../experiments/2026-11-20_md_force_region/RESULTS.md)、[多模块](../experiments/2026-11-22_mb_real_multimodule/RESULTS.md)、`docs/INDEX.md` 第 67 行（ABI 说明） |
| KERNELCRAFT 计划导出 | `force_region.export(spec, fuse=..., globals_map=...)` 和 `write_module_plan()`；模块 config 是 `{"plan_file": ...}`。<br>`export` 内部会做成本选择（`cost.select`），可能拆掉融合组；三方预测写在 `explain["backend_choice"]`（已核，`compiler/kernelcraft/runtime/force_region.py:51-64,145`） | 构造写法照抄 `experiments/2026-11-20_md_force_region/openmm_seam.py:98-135`（含 OpenMM 原生对照：`CustomBondForce` 和 `CustomCVForce`，都开 PBC） |
| 精度 | 首轮固定 OpenMM CUDA `mixed`、JAX 模型 FP32，几何、归约和力累加的类型沿用现有的 | [OpenMM 精度设计](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005659)、[MOLINK 坐标 gather](../projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp) |
| cuEquivariance 环境 | `openmm_dev` 里只有 `cuequivariance` 0.10.0 核心包和 `cuequivariance_torch`。<br>**没有** `cuequivariance_jax`，也没有 `cuequivariance_ops_jax`（已核，site-packages 列表）。<br>`openmm_dev` 是生产环境，不能往里装 | 见 B0 |
| PJRT 头文件 | 仓库内 `sdk/examples/jax_probe/third_party/xla/pjrt/c/` 有三份头文件：<br>• `pjrt_c_api.h`（API 0.114）；<br>• `pjrt_c_api_gpu_extension.h`：有 `PJRT_Gpu_Register_Custom_Call`，`api_version` 1 = typed FFI；<br>• `pjrt_c_api_stream_extension.h`。<br>**没有** `pjrt_c_api_ffi_extension.h`。<br>`pjrt_util.h` 目前只找 Stream 扩展（已核） | 见 B2 |

坐标残差另开实验的条件：如果坐标对拍显示，FP32 绝对坐标的舍入改变了邻居边或力，就单列一个残差实验。

- 比较两条路径：现有路径；在算局部位移、PBC 和截断时保留 OpenMM 坐标残差的路径。
- 全局 `double` 换成双 `float` 排在后面。
- 现有证据：`pair_mlp` 的 GPU 与 float64 参照之差，同 CPU float32 与参照之差几乎相同（jaxmlp_base §3）。所以首轮预期不会触发。

## A. 组合示例：已有 JAX 势 + KERNELCRAFT bias

实验目录 `experiments/<开工日期>_jax_kc_combo/`。

运行环境：

- Python：180 本地的 openmm_dev 副本（只读）；
- 插件：`projects/openmm-kokkos/build/b6-20261127T102558`；**不用** PBS 33940 在读的 `async-20261124T204854`；
- shim 开（`build-k01/cuda-plugin/libprimary_ctx_shim.so`，8.5.2 用 `_v2` 路径）；
- PJRT 插件：NFS openmm_dev 的 `xla_cuda12`，只 dlopen。

### A0. 准备（181 CPU，不占 GPU）

1. **bias 计划**：写 `make_bias.py`，从 water306 构型选 bias，用 `force_region.export` 导出 `fuse=False` 和 `fuse=True` 两份计划文本。
   - 选法：O–O distance 加 O 组对 O 组的 contact（`r0` 0.5 nm，同 DHFR）。
     - 正确性组：2 个 distance + 2 个 contact。
     - 计时组：K ∈ {2, 8, 32}，K 为 CV 总数，K//2 个 distance + K−K//2 个 contact，同 DHFR `md_perf.py`。原稿写成"K 个 distance + K 个 contact"，A4 时已改：`make_bias.py --total`。
   - `d0`、`c0` 取初始构型上的值，**不加** DHFR 那样的 +0.1 nm。DHFR 加了以后，开局 max|F| 到 3.1e3；而 `pair_mlp` 的 max|F| 约 168，Verlet 0.5 fs 的 NVE 扛不住。`k` 写进 RESULTS。
   - 每份计划记下发射数、kernel 数和 `explain["backend_choice"]`。
2. **driver**：写 `combo_driver.py`。在 water306_driver 的基础上，把 KERNELCRAFT 的 MOLINKForce 放进 group 2。
   - 计划路径从环境变量读：`fused`、`unfused`、`native`（OpenMM 原生）、`none` 四种。
   - JAX 势由 manifest 和实例配置加进 group 1；System 不含 NonbondedForce，builder 会自动加零参数的那个。
3. **对拍脚本**：写 `check_groups.py`，在已建 Context 上读三样东西：group 1、group 2、全部 group 的能量与力。
   - group 1 的参照：`pair_mlp_ref.py` 的 float64 暴力对表 + `jax.grad`（CPU）；
   - group 2 的参照：同 driver 的 OpenMM 原生 bias，放在 double Context 里算。
4. **单测**：KERNELCRAFT 的 `test_force_region.py`（设 `KERNELCRAFT_LIB_DIR=build/kernelcraft-abi12`）。改动只在实验目录里，不跑全套。

### A1. 接线冒烟（180，几分钟，按冒烟规则不报计划表）

用 `molink run --manifest molink/forces/manifests/jax_mlp.yaml --driver combo_driver:build --instance … --total-steps 200` 跑一次。

验收：

- 退出码为 0；
- `run.json` 的 `force_indices` 只有零参数 NonbondedForce 和 JaxForce；
- 用 `check_groups.py` 列出 System 的全部 Force 和各自的 group，确认只有预期的四个：零参数 NonbondedForce、JaxForce、KERNELCRAFT bias，外加 driver 自带的 0 个其他力。

### A2. 分组正确性（180，同一次冒烟里做完）

构型：

- driver 初始构型；
- 自身 MD 200 步后的构型。此时原子已经重排，且有分子跨过周期边界。PBC 口径：bias 用最小镜像，原生对照开 `setUsesPeriodicBoundaryConditions(True)`。

| 检查 | 量 | 判据（依据） |
|---|---|---|
| JAX 组 | group 1 的 E、F，对 float64 参照 | \|E_gpu − E_ref\| ≤ 2·max(\|E_cpu32 − E_ref\|, N)，力同理（jaxmlp_base §3 的判据） |
| bias 组 | group 2 的 E、F，对 OpenMM 原生 double | 能量 ≤ √3·δx·Σ‖F_i‖，δx = 2⁻²⁴·max\|x\|；力 ≤ 2 × max\|F_mixed − F_double\|（原生自身的噪声）。这套判据用户 2026-11-20 同意过（md_force_region §2） |
| 组间求和 | 全部组 − (g0 + g1 + g2) | ≤ 2 × 全部组重复求值的噪声。噪声取 ≥ 5 次重复：jaxmlp_base 的教训是 3 个样本估噪声偏小 |
| 融合与不融合 | fused 与 unfused 两份计划的 group 2 | 同 bias 组的判据 |

### A3. 改参数和续跑（180）

1. **改参数**：在已建 Context 上，把一个 bias 的 `k` ×3。下一次求值时：
   - group 2 等于原生 bias 用新 `k` 算的值（判据同 A2）；
   - group 1 与改参前同一构型的差 ≤ JAX 组自身的重复噪声。
2. **确定性基线（先做）**：同一条 `molink run`，用相同初态、相同 seed 一次跑 400 步，跑两遍（目录 `once_a`、`once_b`）。
   - 比较两遍 `energies.csv` 的每一行，以及最终 checkpoint 读回的坐标。
   - 原因：jaxmlp_base §6 里，`pair_mlp` 的两次运行在第 100 步（续跑之前）就差了 5e-7；JAX 路在 GPU 上不保证逐位可复现。这一步先回答"同历史能不能逐位相同"。
3. **续跑**：先跑 200 步（目录 `split`）；然后把 `split` 拷成 `split_r1`、`split_r2`，两个各自续到 400 步。验收：
   - 两份续跑都写 "resuming … at step 200"；
   - 第 200 步读回的坐标、能量、力，与 `split` 的最后一帧逐位相同；
   - `split_r1` 对 `split_r2`：如果第 2 步显示两次直接跑逐位相同，这里就要求逐位相同；否则要求每个记录步的差 ≤ 同一步 `once_a` 与 `once_b` 的差。
   - 直接跑对续跑（`once_a` 对 `split_r1`）只作诊断，不当判据：纯 OpenMM 就会出现这种分叉，见[续跑调查](../experiments/2026-11-27_resume_divergence/RESULTS.md)。
   - 续跑后 `k` 仍是 ×3 之后的值（OpenMM checkpoint 带全局参数，DHFR 读 checkpoint 时验过）。
4. **能量守恒**：报告 400 步 NVE 总能量的漂移（只报数，不设门槛），和 jaxmlp_base §6 里 `pair_mlp` 单独跑的漂移放在一起（400 步 5e-3 kJ/mol）。

### A4. 计时（fulda 5090；先交计划表，用户说"跑"才跑）

1. **前置**：
   - 在 fulda 上用 jaxc 把 `pair_cubic` 重编到 sm_120；
   - 用前查负载（`nvidia-smi`、`uptime`），通知 openmm-ES，用完再通知。
2. **臂**：同一个 Context 构造方式，同一个 driver，同一初态，共 10 个臂：
   - `none`（只有 JAX）；
   - 每个 K 各三个：`unfused`、`fused`、`native`，K ∈ {2, 8, 32}。
3. **协议**：沿用 DHFR 计时脚本 `md_perf.py`：10 轮 × 2000 步，预热 500 步，每轮打乱顺序，与 `none` 配对，95% bootstrap 区间。
   - **与原稿不同**：原稿是 3 轮、预热 200 步。原因：bias 的附加成本在 µs 量级（DHFR 上 +5 到 +391 µs）；DHFR 用 10 轮才把区间压到 ±0.2 µs，3 轮区分不了。
4. **记录**：一次性成本分开记，包括导出（Python 编译）、建 Context、第一次力评估。另外记峰值显存，以及每个臂的发射数和 kernel 数。
5. **停止条件**：计时前先按 A2 的 bias 组判据核对一遍，任何一臂不过就停。若 K = 2 时融合计划与不融合相同（同种 CV 只有 1 个时没有可融合的），如实写。只有计划的发射数真的变了，才比较时间。
6. **耗时估计**：依据是 180 上 `pair_mlp` 1.22 ms/步。10 臂 × 10 轮 × 2500 步 × 约 1.3 ms ≈ 5.4 分钟，加上建 Context。5090 上单步多少还没测，以实测为准。

### A5. 交付

- 可执行示例：`combo_driver.py`、`make_bias.py`、实例配置、`run_180.sh`（A1–A3）、`run_fulda.sh`（A4）。
- `RESULTS.md` 写清：
  - 每一步的命令、运行目录；
  - 判据各项的实测值和门槛；
  - 续跑日志；
  - 原始计时（每轮的值）。
- **首次验收看 A1–A3**。A4 的差值如果接近轮间波动，照实写。
- 之后可以独立做的：合成单个 Force（M-B：JAX 模块和 KERNELCRAFT 模块挂同一个 MOLINKForce），以及异步重测。本计划不做。

## B. 自有等变模型：打通 cuEquivariance 算子

**详细设计（2026-12-03）见 [`DESIGN_2026-12-03_CUEQ_ROUTE_B.md`](DESIGN_2026-12-03_CUEQ_ROUTE_B.md)**：cue 的 FFI handler 以 C 符号导出（下文"只能经 Python capsule 取到"的风险不成立）；CUDA lowering 写进 HLO 的进程内 handle 已由 B2-0 判定：当前单 plan 探针跨进程可复现，走 H1，不需要 H2 的 MLIR 改写与 XLA 整模编译。

**模型架构和权重用自有模型。** NVIDIA cuEquivariance 只提供等变算子，模型和运行路径都不依赖 MACE 或 `mace-jax`。

- 先选一个实际会用到的通道式等变张量积。
- 模型还没定时，用一个形状写明的最小等变张量积当技术探针；真实模型形状下的结论，等之后实测。

参考：[NVIDIA JAX 算子文档](https://docs.nvidia.com/cuda/cuequivariance/tutorials/jax/poly.html)、[JAX FFI](https://docs.jax.dev/en/latest/ffi.html)、[OpenXLA PJRT FFI](https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api_ffi_extension.h)。

实验目录 `experiments/<开工日期>_cueq_probe/`。

### B0. 环境（**先问用户**，不擅自建）

**2026-12-03 进展**：环境已由用户建好，叫 `openmm_dev_cueq`。用户回答"是生产环境吗？"："是"，登记见项目 `CLAUDE.md` 环境表。下面拟议的版本全部装上，pip 没有报冲突：jax/jaxlib/jax-cuda12-plugin/jax-cuda12-pjrt 0.11.1；cuequivariance、-jax、-ops-jax-cu12、-ops-cu12 都是 0.10.0。kasuga01（2080 Ti）上 `jax.devices()` 得到 `[CudaDevice(id=0)]`，`cuequivariance_jax` 能 import，证据 `experiments/2026-12-03_cueq_probe/env_check.log`。180（2080 Ti，驱动 620.70.06）上已记录 ops `.so` 路径与 `ldd`，并完成 B2-0 handle 判定，见 [`RESULTS.md`](../experiments/2026-12-03_cueq_probe/RESULTS.md)。

- `cuequivariance_jax` 和 `cuequivariance_ops_jax` 要装在一个新的实验环境里。`openmm_dev` 是生产环境，不能装。
- 拟议：新建实验环境（名字待定），钉住 `jax`、`jaxlib`、`jax-cuda12-plugin` 0.11.1，与 MD 进程 dlopen 的 PJRT 插件同版本，这样 jaxc 编出的 `.pjrt` 能在现有模块里反序列化。在里面装 `cuequivariance-jax` 和 `cuequivariance-ops-jax-cu12`，版本与核心包 0.10.0 匹配。
- 这几个版本能不能共存是 B0 要实测的第一件事。冲突就记下冲突，回来问用户，不降级、不换 jax。
- 建好后记录 GPU、驱动、CUDA wheel、jax / jaxlib / PJRT 插件 / cuEquivariance 前端 / ops 的版本，以及 ops `.so` 的路径和 `ldd`。
- MD 进程仍然用 openmm_dev（不 import JAX），只 dlopen ops `.so`。所以 ops `.so` 依赖的 CUDA 库要在 MD 进程里能解析，`ldd` 就是看这个。

### B1. 算子与梯度（已通过；kasuga01 2080 Ti，用户确认替代 180）

**2026-12-03 结果**：两档容量 `15837/46665` 全部通过。`cueq32 − ref64` 能量差 1.755e-7、力差 1.230e-7、VJP 最大 2.711e-8；等变性偏差不超过 naive FP32 的 2 倍；有限差分最大误差 1.180e-9（门槛 1e-5）。`naive32` 无 custom_call，`uniform_1d` 恰好一个 `uniform_1d_cuda`（api_version 1，handle 0）。详见 [`RESULTS.md`](../experiments/2026-12-03_cueq_probe/RESULTS.md)。

1. **固定参数**并写进 RESULTS：irreps、通道布局（mul_ir 还是 ir_mul）、FP32、权重、边数。
   - 边数取两档：15837（DPA4 压实后的 C2）和 46665（306 原子全对容量），与已有导出物对齐。
2. **两臂**用同一数学定义：纯 JAX（`jnp` einsum 或现有写法），以及 cuEquivariance `segmented_polynomial`。另有 float64 纯 JAX 臂当参照。
3. **前向和 VJP**：两臂在相同输入下与参照比较。
   - 判据：|cueq − ref| ≤ 2 × max(|jax32 − ref|, 重复噪声)，与 jaxmlp_base §3 同形。
4. **等变性**：随机旋转 R，比较 `f(R·x)` 与 `D(R)·f(x)`。判据用纯 JAX FP32 臂在同一 R 下的偏差 × 2。
5. **力**：把算子接进一个依赖坐标的标量能量，`value_and_grad` 的力对 float64 参照，判据同第 3 步。另做有限差分核对，步长和依据照 `tests/test_jaxmlp_pair_mlp.py`。
6. **后端**：报告实际选中的 GPU 后端，即 lowering 里的 custom_call 目标名、`backend_config`、`api_version`。如果在 sm_75 上退回非 CUDA 实现，要标明，并另在 sm_120 上测（属于 B3 的 fulda 计划）。

### B2. 导出和进程内装载

0. **B2-0 handle 判定（已通过，H1）**：在 180 上用 `C=15837` 的单 plan `uniform_1d` 探针，两个独立导出进程均返回 handle `0`；无 Python/JAX 的 C 程序绑定 CUDA primary context、`dlopen` 预载库后分别回放两份 plan，均返回 `0`，耗时 0.650872 s / 0.596282 s。录制参数逐项相同。详见 [`RESULTS.md`](../experiments/2026-12-03_cueq_probe/RESULTS.md)。当前不触发 H2；正式模块仍逐 plan 核对 handle。
1. **lowering 取证（已通过）**：B2-1 在 kasuga01 上对两臂前向/VJP 执行 `jax.jit(...).lower()`。naive32 前向/VJP 均无 custom_call；cueq32 前向/VJP 各恰好一个 `uniform_1d_cuda`（api_version 1，handle 0/1），VJP 没有落回 naive。证据 `run_b2_1/result.json`。
2. **符号取证**（只读，决定可不可行）：对 ops `.so` 做 `nm -D`，看 cuEquivariance 的 XLA FFI handler 有没有以 C 符号导出。
   - 有：可以在 C++ 里 dlsym 拿到 handler。
   - 只能经 Python capsule 取到：MD 进程不 import JAX 就拿不到，B2 停在这里，回报缺失的符号或接口、版本和复现命令。
3. **独立探针（B2-3 编译已通过）**：已复制 `sdk/examples/jax_probe` 到 `experiments/2026-12-03_cueq_probe/pjrt_probe/`，不改原件；在 `pjrt_util.h` 的扩展遍历里加 `PJRT_Extension_Type_Gpu_Custom_Call`。
   - jaxc 在 **编译前** dlopen ops `.so`，回放 plan，用 `PJRT_Gpu_Register_Custom_Call`（`api_version` 1，handler 指针来自 dlsym）注册 `uniform_1d_cuda`。
   - 前向/VJP MLIR 均成功生成 `.pjrt`（58408/74533 bytes，sm_75，PJRT 0.114）；无 meta、错库、错 handle、错符号四个负对照全部按预期失败。
   - B2-4 已通过：探针模块在 `DeserializeAndLoad` 前注册 cueq；干净 C++ 进程通过 abi.module 执行 donation 兼容模型，能量误差 1.755e-7、力误差 1.256e-7，噪声 0 / 4.098e-8；错 plan 路径按预期拒绝；无 JAX/Python 共享库依赖。
4. **放进正式路径（已完成，2026-12-03；用户："那么你 修一下 然后 继续 补一补"）**：
   - `molink/jaxmlp/export.py:261`：遇到 custom_call 目前直接退出。改成：只放行 `--custom-call-lib` 声明过的目标，meta 里写 `custom_calls: [{target, api_version, library}]`；未声明的照旧退出。
   - `jaxc.cpp`、`sdk/modules/jax_mlp/jax_mlp_module.cpp`：按 meta 注册。缺库、缺符号、目标未注册时，create 报错要写清楚是哪个目标、哪个库。
5. **验收（已通过，kasuga01 2080 Ti，证据见 RESULTS.md 的 B2-2/B2-5 节）**：
   - 在干净的 OpenMM 进程里（openmm_dev，进程结束时断言 `'jax' not in sys.modules`），由 MOLINK 装载 `.pjrt`，算出的能量和力按 B1 判据正确。
   - 故意给错库路径，报错能指出缺的是什么。
   - **回归**：用改过的模块跑 jaxmlp_base §3 的 `pair_mlp` 单点（`pair_mlp_gpu.py`），结果与改动前在运行间噪声内；DPA4 压实版装载正常。

### B3. GPU 取证，再扩到整模（fulda，有 nsys；先交计划表）

> **已做（2026-12-04）**：整模用 MACE-OFF24 medium；5090 A4 计时 cueq 1.914 / 纯 JAX 6.575 / openmm-ml + mace-torch 26.80 ms/步；nsys 确认前向与反向都走 cue kernel；首次启动经加速后为 10–17 s。见 `experiments/2026-12-04_mace_fulda/RESULTS.md`、`experiments/2026-12-04_cueq_cache/RESULTS.md`。以下为原计划。

1. 在实际 OpenMM 调用链上抓 nsys（180 没有 nsys，jaxmlp_base §5 记过），核对：
   - 前向加反向确实走 cuEquivariance 的 kernel；
   - trace 里能定位到 NVIDIA kernel 名。
2. B1、B2 通过后，用同一个自有模型、相同权重、相同邻居策略和精度，比较纯 JAX 与 cuEquivariance 两臂。
   - 在两档边数（同 B1）下测整步开销，协议同 A4（10 轮、配对、bootstrap）；
   - 记能量、力、峰值显存、编译时间。
3. **停止条件**：厂商入口不能由当前 PJRT 从 C++ 注册时，交回缺的符号、接口或版本以及复现命令，整模暂缓。
4. **整模用哪个自有模型**：要用户指定（见未确认）。

## 机器、资源与回传

- **机器分工**：
  - 依赖诊断、CPU 对拍、导出、探针编译在 181（只用 CPU）；
  - 正确性冒烟在 180，每条新代码路径一次，几分钟内停；
  - 计时和 nsys 在 fulda 5090：先交计划表，写清命令、负载、预计耗时、输出目录，用户说"跑"才跑；用前问 openmm-ES、用后通知。
- **不动**：
  - 生产环境：`openmm_dev`、`openmm_8.6_dev`、`openmm_dpa4c`、180 上的 openmm_dev 副本；
  - PBS 33940 已结束，相关构建与合入记录见 [11 月 30 日交接](HANDOFF_2026-11-30.md)。
  - A 只读 `molink/runtime/`（`molink run` 的 force_provider 路径不经过 Sidecar）。
- **每条记录写明**：代码改动（文件和快照）、GPU、驱动、OpenMM / PJRT / CUDA 版本、插件和模块路径、shim 开没开。
- **计时口径**：每次同步到结果可用的边界。编译、首次装载、稳态、完整作业时间、峰值显存分开记；profiler 单独采，不和计时混在一起。
- **停在验收点**：误差越界、边容量溢出、没装载预期算子，都先停下回报。结果接近轮间波动时如实报；要补测，先说明需要区分的是哪个差异。
- **回传**：A、B 各一个 `RESULTS.md`，附命令、配置、能量和力的误差、续跑或装载日志、计时原始值。
  - B 的"可用"以 OpenMM 进程内执行为准；
  - B 的性能结论以同配置下的整步实测为准。
- **commit**：每一步通过冒烟后，在 `.commit_drafts/` 写草稿，不跑 git。

## 论文落点

[论文 v4](archive/docs/PAPER_DRAFT_v4.md) 的主结果继续用三项：DHFR 宿主内编译、DPA4 / `pair_mlp` 复用部署、JAXPBSA 准入闭环。

- PTP1B 的 C2 对拍和完整作业异步结果，归到 openmm-ES 应用案例。
- A 的同 Context 组合可作为示例。A3 的续跑判据与 A4 的净开销见当前进度，整作业三方对照单列为 TODO[2c]。
- B 要有正确的宿主内执行和实测性能后，才补结果。
- H2 力模块准入，只在需要扩展论文那一项主张时单列。

## 未确认（Claude 推断）

- B3 的"自有等变模型"具体是哪一个、权重在哪：文中没写。DPA4 是 deepmd 的模型，算不算自有不知道。
- cuEquivariance 的 JAX ops 能否在纯 C++ 的 PJRT 进程里注册，取决于它是否以 C 符号导出 FFI handler（B2 第 2 步查），以及 typed FFI 的 handler 是否必须在编译期就注册。这两点都没实测。
- A3 第 2 步和 A4 原先各有一条推断，已经实测，答案见上面的"进度"：同历史不逐位相同；固定差量不出融合的开销。
- A4 的 Context 间固定差（三个相同的只有 JAX 的 Context 每步差约 22 µs）原因不知道。猜测在 JAX/PJRT 那一段，没查。
- 插件用 `b6-20261127T102558` 是我的选择：它是 11-27 的最新源码，也避开了 PBS 在读的构建。A1–A4 都用它跑过。
