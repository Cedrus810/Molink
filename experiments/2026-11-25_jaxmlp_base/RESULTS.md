# JAX 作为 MLP 底座 任务 1：通用导出工具 + 通用运行期模块（2026-11-25；导出 181 CPU，验证 180 2080 Ti）

计划 `docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md` 任务 1。用户 2026-11-25："好了 然后你继续往下干吧"（JAX 底座计划解挂）。

## 0. 做了什么

| 文件 | 内容 |
|---|---|
| `molink/jaxmlp/__init__.py`、`models/__init__.py` | 包（构建期才 import；`import molink` 不碰它） |
| `molink/jaxmlp/export.py` | 通用导出：按边形式 `edge_energy(src, dst, vec_nm, mask, g)`（OpenMM 邻居表、最小镜像、截断内对压实、空槽填安全值）与基本形式 `energy(pos_nm, box, g)`（对应 TorchForce 的 forward）；全局参数 `globals`；求力、静态形状、lowering、meta（`format`、`form`、`globals`、`signature`、`arch`）、CPU 参照 |
| `molink/jaxmlp/models/dpa4.py` | DPA4 适配器（由 `sdk/examples/jax_dpa4/export_dpa4.py` 搬来，运算顺序不变） |
| `sdk/modules/jax_mlp/jax_mlp_module.cpp`、`build.sh` | 通用运行期模块（由 `jax_dpa4_module.cpp` 复制）：按 meta 的 form 绑缓冲（基本形式不要邻居表）、globals（host double[G] → 设备 → PJRT 输入）、create 时核对 signature / 原子数 / 周期 / 全局参数名 / GPU 架构，没开 shim 时打一行提示（不拦） |
| `tests/test_jaxmlp_export.py` | 7 个不用 GPU 的测试（解析对势对拍、空槽有限、溢出标记、未知元素、基本形式 + 全局参数、签名） |

与计划的差别：`make_fn` 去掉了没用的 `atype` 参数（`make_fn(model, n, cap, periodic, cap2=None, n_glob=0)`）；没有全局参数时 `g` 传 `None`（为了让 DPA4 的 HLO 与旧版逐字相同）。

## 1. 结果

**CPU（181，`export_compare.sh`）**：旧 `export_dpa4.py` 与新 `molink.jaxmlp.export` 各导出一次 DPA4（water2 非周期、cubic 306 原子周期、water2 压实 C2 = 12）：
`model.mlir` 三份都**逐字相同**；6 份 CPU float32 参照（edge_in / edge_out / cubic / md 等）能量、力**逐位相同**。
（第一次 water2 / cubic 不同：新版在不压实路径里把最小镜像差算了两次；改为每条路径只算一次后相同。）

**单元测试**：`tests/test_jaxmlp_export.py` 7 passed（openmm_dev，`JAX_PLATFORMS=cpu`）。

**GPU（180，`run_180.sh` → `run_180/`）**：

| 项 | 结果 |
|---|---|
| DPA4：新模块 + 新导出、新模块 + 旧 `.pjrt`（交叉）对旧模块 + 旧导出 | 开 shim：15 / 16 PASS；不开 shim：8 / 8 PASS。唯一 FAIL 见下 |
| 判据 | 旧模块 + 旧导出建 3 个 Context，两两最大差为噪声 N；差值 ≤ 2·N（能量、力各自） |
| 架构不符（meta 写 sm_120，本卡 sm_75） | PASS：create 报 "executable compiled for sm_120, this GPU is sm_75 (recompile with jaxc on this GPU)" |
| 基本形式 + 全局参数（`spring_model.py`：E = ½·k·\|x0 − x1\|²）对 HarmonicBondForce(r0 = 0) | PASS：k = 100、`setParameter` 改 200 后，力相同、能量在 float32 坐标舍入内 |
| 不开 shim | 结果与开 shim 在噪声内；stderr 有 "shim not active" 提示 |

唯一 FAIL：开 shim 那轮 edge_out 交叉 |dE| 1.58e-5 > 2 × 5.75e-6。噪声只用 3 个样本估，偏小：同一算例不开 shim 那轮 N = 2.55e-5，之前的运行里旧模块对旧模块差到 4.2e-5（相对 1e-10）。所有新旧差别都在相对 4e-11 以内，与旧模块自身的运行间差别同量级——属判据样本不足，不是错误。

**判据为什么不是"逐位相同"**（计划原写逐位）：
- 同一模块、同一 `.pjrt`，换个 Context 结果就差末位（旧模块 edge_in 能量 −401353.86064 / −401353.86068）；
- 同一 MLIR 编两次，`.pjrt` 不逐字相同（`run.txt`："recompile water2: DIFFERS"）。
→ 这条 JAX 路在 GPU 上不逐位可复现（推断：XLA 的 scatter-add 等用原子加、编译时的自动调优；没查）。

## 2. 施工中遇到的

- **181 系统 gcc 16 编的二进制在 180 上不能跑**（"CPU ISA level is lower than required"）：11-19 的 `jaxc`、`libmolink_jax_dpa4.so` 都是。用 openmm_dev 的 conda 编译器重编到 `build/jax_probe/`、`build/jax_dpa4/`（同一源码）。新模块一开始就用 conda 编译器。
- 180 本地 openmm_dev 副本没有 JAX 的 CUDA PJRT 插件，用 NFS openmm_dev 的（只读，dlopen）。
- `jaxc` 第一次编 water2 用了 1014 s（NFS 冷启动），之后每份 3–29 s。
- MOLINKForce 的 CUDA kernel 要在脚本里 `loadPluginsFromDirectory`（同 `test_jax_dpa4_openmm.py`）。
- 本窗口的一个失误：等 180 结果的后台条件写错，结果 04:05 就出了，到 08:44 才读到。

## 3. 任务 2：第二个模型 pair_mlp（换模型不改代码）

用户 2026-11-25："好的 走起来"。
- 新增只有模型适配器 `molink/jaxmlp/models/pair_mlp.py`（对势 MLP：fc(r)·[A·exp(−r/0.03) + 8 高斯基 → 16 tanh → 1]，rc 0.5 nm，按元素对一套参数；
  不声明 handles_padding，空槽由导出工具填）与测试 `tests/test_jaxmlp_pair_mlp.py`。
- **没改代码**：`molink/jaxmlp/export.py`、`sdk/modules/jax_mlp/jax_mlp_module.cpp`、`build.sh` 与任务 1 结束时的快照 `snap_t1/` 逐字相同（`cmp`）。
- 单元测试：pair_mlp 5 项 + 导出工具 7 项，12 passed（CPU）。reference 的力对有限差分核对（判据依据写在测试里）；导出函数对 reference 的能量用一阶舍入上界 2^-24·max|x|·Σ‖F‖ 判。
- 导出（181 CPU，`export_pair_mlp.sh`）：phaseA cubic 306 原子水盒，周期，容量 46665（全部原子对，不压实）；截断内约 7100 对。
- 180 GPU（`run_pair_180.sh` → `run_pair_180/`；A 段 `pair_mlp_gpu.py` 不 import jax，B 段 `pair_mlp_ref.py` 在 CPU 算参照）：
  判据 |E_gpu − E_ref| ≤ 2·max(|E_cpu32 − E_ref|, N)，力同；ref = float64 暴力对表 + jax.grad（不经导出工具、不经 PJRT），cpu32 = 导出函数在 CPU 上用 float32 坐标。

| 项 | GPU − ref | cpu32 − ref | 结果 |
|---|---|---|---|
| 单点 cubic | \|dE\| 2.29e-5，max\|dF\| 1.9e-4（max\|F\| 168） | 2.29e-5 / 1.9e-4 | PASS |
| 单点 md | 1.62e-5 / 1.96e-4 | 1.62e-5 / 1.93e-4 | PASS |
| 闭环 Langevin 300 K、0.5 fs，500 步，每 100 步 | \|dE\| ≤ 3.3e-5，max\|dF\| ≤ 4.8e-4 | 同量级 | 5 / 5 PASS |

  GPU 与参照之差和"float32 坐标"本身带来的差几乎相同：误差全部来自 float32 坐标。pair_mlp 的 GPU 结果 3 个 Context 能量相同（差 1e-13），不像 DPA4 那样有运行间噪声。

## 4. 任务 3：DPA4 边压实（`count_pairs.py`、`export_c2.sh`、`compact_check.py`、`run_c2_180.sh` → `run_c2_180/`）

用户 2026-11-25："继续干"。导出工具里早有压实路径（任务 1 从旧版搬来），本任务不改代码。
- C2：phaseA cubic / md 两个构型截断（0.6 nm）内对数 12486 / 12669（11-19 NVE 文件里只有能量、没有坐标，没用上），
  C2 = ceil(1.25 × 12669) = 15837（1.25 是 Claude 定的余量）。边槽从 46665 降到 15837。CPU 参照与不压实版一致（cubic −20469397.4598）。
- 180（2080 Ti，mixed，shim 开）：

| 项 | 结果 |
|---|---|
| 正确性：压实对不压实，各 3 个 Context | cubic max \|dE\| 4.4e-4（噪声 4.9e-4 / 2.5e-4）、max \|dF\| 9.5e-3（噪声 1.0e-2 / 5.9e-3）；md 同量级；PASS |
| 溢出负对照（C2 = 12476 = cubic 截断内对数 − 10） | 第 2 次评估报错："neighbor pairs exceeded the exported capacity (… pairs within the cutoff 12476) … re-export with larger --capacity / --pair-capacity"；PASS |
| 计时（Verlet 0.5 fs，预热 20 步，100 步 × 3 轮） | 不压实 70.62 ms/步 → 压实 **25.47 ms/步（2.77 倍快）** |

- 对照（不同次测量，只作参考）：11-19 在 183（同为 2080 Ti）上 DeepmdForce（torch `.pt2`）14.3 ms/步。压实后 JAX 路仍慢约 1.8 倍；差在哪由任务 4 拆。

## 5. 任务 4：编译后有没有核融合（`run_hlo_180.sh`、`analyze_hlo.py`；dump 在 `hlo_dump_full/`、`hlo_dump_c2/`）

回答用户 2026-11-19："我们编译 jax 的时候 难道就没有核融合吗"。在 180 上用带 HLO dump 的编译选项重编（`make_dump_options.py`，11-20 起头的那份），数优化后 HLO：

| | 不压实（C 46665） | 压实（C2 15837） |
|---|---|---|
| fusion 指令 | 334（kLoop 178、kInput 156） | 338（kLoop 179、kInput 159） |
| cuBLAS 矩阵乘（`__cublas$lt$matmul`） | 160 | 162 |
| while 循环 | 0 | 0 |
| 每次力评估发射 kernel 的指令（ENTRY 内） | 494 | 500 |

- **有融合**：XLA 把逐元素与归约融成约 335 个 kernel，矩阵乘走 cuBLASLt，一次力评估约 500 次 kernel 发射。
- 压实只改变每个 kernel 处理的边数，kernel 个数几乎不变；压实后 25.5 ms/步 ÷ 约 500 个 kernel ≈ 平均 50 µs / kernel，
  发射开销（每次几 µs，合计约 2–3 ms）不是主因。
- **时间分布没拆**：180 上没有 nsys（`which nsys`、`/opt/cuda/bin`、`/usr/local/cuda/bin` 都没有）。按计划不另找机器。
  要拆"与 DeepmdForce 14.3 ms/步 的差在哪"（矩阵乘、gather / scatter，还是 deepmd 的 Triton kernel 本身更快），需要在有 nsys 的机器上跑。

## 6. 任务 5：`JaxForce` 构造器 + 接进 `molink run`（`run_molink_180.sh` → `run_molink_180/`）

用户 2026-11-25："你先做任务5"。
- 新增 `molink/jaxmlp/force.py`：`JaxForce(model_dir, module=None, pjrt_plugin=None, force_group=None)` 返回一个 MOLINKForce（同 TorchForce 只返回一个 Force）；
  按 meta 的名字 / 顺序 / 默认值 addGlobalParameter，按边形式自动 addNeighborList；`ensure_neighbor_source(system, rcut, periodic)` 在 System 没有
  NonbondedForce 时加一个零参数的（MOLINKForce 建邻居表要求 System 里有带 cutoff 的 NonbondedForce，`NeighborPairsCuda.cpp:248`，计划里待核实的这一点已核实）。
  路径不给时取环境变量 `MOLINK_JAX_MLP_LIB`、`MOLINK_PJRT_PLUGIN`；设了 `OPENMM_KOKKOS_PLUGIN_DIR` 就自动 loadPluginsFromDirectory。
- 新增 `molink/forces/entries/jax_mlp.py`（`check` 核对原子数、周期、已有 NonbondedForce 的 cutoff；`build` 返回 [零参数 NonbondedForce（需要时）, JaxForce]）
  与 `molink/forces/manifests/jax_mlp.yaml`（校验通过）。
- 测试：`tests/test_forces_jax_mlp.py` 9 项 + 已有 `test_forces_openmm_force.py`、`test_run.py`，33 passed（不用 GPU）。
- 180 端到端（`molink run`，11-19 的 water306_driver：306 原子水、Verlet 0.5 fs、CUDA mixed、shim 开；driver 不含 NonbondedForce → builder 自动加）：

| 运行 | 结果 |
|---|---|
| pair_mlp 一次 400 步 | 退出 0；NVE 总能量 1732.2384 → 1732.2435（400 步漂 5e-3 kJ/mol）；2.4 ms/步（含每 100 步的能量查询与写 checkpoint） |
| pair_mlp 200 + 续到 400 | 两次都退出 0，第二次 "resuming … at step 200"；与一次跑完相比，第 100 步（续跑之前）就差 5e-7、第 400 步差 4.6e-5——来自 JAX 路 GPU 力的运行间不确定性（§1），不是续跑带来的 |
| DPA4 压实版一次 400 步 | 退出 0；26.4 ms/步；NVE 总能量第 100 步 −20470084.9075、第 400 步 −20470082.7494 |

- **与 torch 版对照**（同一 driver、同一初速；11-19 `experiments/2026-11-19_dpa4_molink_run/RESULTS.md` 的 DeepmdForce）：第 100 步 −20470084.9085、第 400 步 −20470082.7499。
  两种实现（JAX 导出、torch `.pt2`）的 NVE 轨迹总能量吻合到约 1e-3 kJ/mol（相对 5e-11），与 DeepmdForce 自身的重复计算噪声（约 1e-3）同量级。

## 7. 任务 7：OpenMM 8.6.1 也编一份插件，冒烟（`build_mb86.sh`、`smoke86.py`、`run_pair86_180.sh` → `run_pair86_180/`）

用户 2026-11-25："先做上"。
- 构建（181）：`projects/openmm-kokkos/build/mb86-20261125T104726`，插件源码不改。OpenMM、Python 3.14、swig 用 `openmm_8.6_dev`；
  8.6 环境里没有 nvcc / conda 编译器 / CUDA 头文件，编译器、Kokkos（sm_75）、CUDA 头文件与 libcuda stub 用 `openmm_dev` 的（两个环境都只读）。
  注意：构建出来的 RPATH 把 `openmm_dev/lib` 排在前面（Kokkos 链 cudart 带进来的），`ldd` 解析到 8.5.2 的 libOpenMM.so；
  实际在 8.6 进程里，`/proc/self/maps` 显示 OpenMM 全部是 8.6 环境的（同名库已由 openmm 包先装入），只有 libcudart.so.12.9 来自 openmm_dev（8.6 环境没有 cudart）。
- 冒烟（180，`openmm_8.6_dev` 的 Python 3.14 进程，OpenMM 8.6.1 b399af4；PJRT 插件仍用 openmm_dev 的 xla_cuda12，只 dlopen）：
  pair_mlp 单点 cubic / md 与 500 步闭环全部 PASS（判据同 §3）；与 8.5.2 的同一单点比 |dE| 1e-13、max|dF| 3e-5（= 运行间噪声），坐标相同。
  → CUDA 12 的 PJRT 插件在 8.6 进程里能用（计划里待测的这一点）。
- **发现的问题：primary-context shim 在 8.6 下不生效**。`LD_PRELOAD` 了（maps 里有），模块仍报 "shim not active"。
  原因已核实：8.6 的 `libOpenMMCUDA.so` 导入的是 `cuCtxCreate_v4`（`nm -D`），shim 只拦 `cuCtxCreate_v2`（`src/shim/primary_ctx_shim.cpp:53`）；8.5.2 导入的是 `_v2`。
  后果：结果对，但每步多一次 context 切换（11-19 实测 shim 关时每步 4.3–4.5 ms）。修法是给 shim 加 `cuCtxCreate_v4` 的拦截，待用户定。

## 8. primary-context shim 加 `cuCtxCreate_v4`（`shim_check_180.sh` → `run_shim_180/`）

用户 2026-11-25（对"给 shim 加 cuCtxCreate_v4 的拦截吗"）："可以"。
- 改 `projects/openmm-kokkos/src/shim/primary_ctx_shim.cpp`（改前快照 `snap_shim/`）：接管逻辑抽成 `takeOver`，`cuCtxCreate_v2` 与新加的 `cuCtxCreate_v4` 共用；
  `_v4` 的 `CUctxCreateParams` 非空且带执行亲和性 / CIG 参数时不接管，转给真正的 `cuCtxCreate_v4`。`cuCtxDestroy_v2` 不变（8.6 仍用 `_v2` 销毁，`nm -D` 核实）。
- 新 shim 编在 `build/shim/libprimary_ctx_shim.so`（conda 编译器）；**共用的 `build-k01/cuda-plugin/libprimary_ctx_shim.so` 没替换**，待用户定。
- 180 核对（pair_mlp 单点 + 500 步闭环，`OPENMM_PRIMARY_CTX_SHIM_VERBOSE=1`）：

| | 500 步闭环 ms/步 | "shim not active" | shim 接管日志 | 参照判据 |
|---|---|---|---|---|
| OpenMM 8.6.1 + 旧 shim | 8.73 | 7 次 | 无 | — |
| OpenMM 8.6.1 + 新 shim | **1.22** | 0 | 7 次 `cuCtxCreate_v4` | 0 failures |
| OpenMM 8.5.2 + 旧 shim | 1.23 | 0 | 7 次 `cuCtxCreate_v2` | — |
| OpenMM 8.5.2 + 新 shim | 1.12 | 0 | 7 次 `cuCtxCreate_v2` | 0 failures |

  8.6 下 shim 生效后每步 8.73 → 1.22 ms（7.2 倍），与 8.5.2 持平；8.5.2 的 `_v2` 路径不受影响。

## 未确认（Claude 推断）

- JAX 路 GPU 结果不逐位可复现的原因（原子加 / 自动调优）没查。
- 噪声判据的 2 倍余量是 Claude 定的；3 个样本估噪声偏小，下次应多取几次或跨运行合并。
