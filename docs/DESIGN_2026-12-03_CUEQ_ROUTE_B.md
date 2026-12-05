# 路线 B 详细设计：cuEquivariance 算子经 JAX 导出、在 OpenMM 进程内执行

2026-12-03 起草（JST），状态：**Claude 起草；运行期编译口径与 PJRT 插件已由用户确认。B0–B2 已完成（2026-12-03），B3 已做（2026-12-04，MACE-OFF24 medium）**。后续工作见 [12 月 4 日交接](HANDOFF_2026-12-04.md)"下一轮可做的事"。工作区 `/home/ruigengji/molink`。

> **运行期必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`**（运行脚本里设；用户 2026-12-04："写脚本但是务必文档提示之后所有人"）。这是 cue 0.10.0 未公开的变量，用来限定 uniform_1d 的候选算法；5090 首个 Context 从 46–67 s 降到约 10 s，稳态与正确性不变。见 [`experiments/2026-12-04_cueq_cache/RESULTS.md`](../experiments/2026-12-04_cueq_cache/RESULTS.md)。升级 cue、换模型或换架构后要重新验证。

本文是施工计划 [`PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md`](PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md) B 节（B0–B3）的详细设计。计划里的验收判据和停止条件照用；本文补的是：已核事实（§2）、跨进程 handle 问题和两种做法（§4）、各文件的具体改动（§5）、逐步施工与验收（§6）。

## 必读（开工前）

| 文件 | 为什么 |
|---|---|
| 本文 §2、§4、§6 | 事实、核心难点、施工顺序 |
| `molink/jaxmlp/export.py:255-283` | 现有导出：lower、custom_call 拒绝、meta 字段 |
| `sdk/examples/jax_probe/pjrt_util.h`、`jaxc.cpp`；`sdk/modules/jax_mlp/jax_mlp_module.cpp:164-280`（create） | 现有编译与装载路径，改动落点 |

## 0. 用户原话

- 2026-12-03："好的 我们创造了 一个 openmm_dev_cueq 环境 你要往里装啥 赶快说"
- 2026-12-03（回答"`openmm_dev_cueq` 是生产环境吗？"）："是"
- 2026-12-03："那么你 直接给 设计稿 详细设计稿"
- 2026-12-03（回答运行期原则）："允许 cueq plan 编译，只禁止 XLA 整模编译"。
- 2026-12-03（回答 PJRT 插件）："改用 openmm_dev_cueq 的 jax_cuda12_plugin"。
- 2026-12-03（回答是否开工）："现在开始 B2-0"。
- 2026-12-03（看完 B1–B2-4 验收报告后）："那么你 修一下 然后 继续 补一补"。→ 修验收发现的 4 处问题，完成 B2-2、B2-5。
- 路线 B 的来由与范围见施工计划 B 节和 [11 月 30 日交接](HANDOFF_2026-11-30.md)"cuEquivariance 路线 B"一行；用户关于"JAX 底座替代 openmm-torch、MD 进程不带 torch/jax"的原话见 [`PLAN_2026-11-23_JAX_OPERATORS.md`](PLAN_2026-11-23_JAX_OPERATORS.md) §0。

## 1. 目标与范围

**目标**：自有 JAX 等变模型里的 cuEquivariance 张量积，经 `molink.jaxmlp.export` → `jaxc` → `.pjrt`，在 OpenMM 进程（openmm_dev，不 import jax）里由 `jax_mlp` 模块执行，能量和力按 B1 判据正确，`nsys` 能看到 cuEquivariance 自己的 CUDA kernel。

**首个交付**：一个形状写明的探针张量积（§5.1），单算子走通"导出 → 编译 → 新进程装载 → 执行"。

**不做**：
- 不依赖 MACE / `mace-jax`；
- 不做 `indexed_linear`（cuBLAS 那条）和 triangle 系列算子，首轮只做 `uniform_1d`；
- 不往任何生产环境装包（`openmm_dev`、`openmm_dev_cueq`、`openmm_8.6_dev`、`openmm_dpa4c` 及 180 副本），只读使用；
- 不改 MOLINKForce 插件和 runtime。

## 2. 已核事实（2026-12-03，本窗口实测）

| 事实 | 依据 |
|---|---|
| `openmm_dev_cueq`：jax / jaxlib / jax-cuda12-plugin / jax-cuda12-pjrt 0.11.1；cuequivariance、-jax、-ops-jax-cu12、-ops-cu12 都是 0.10.0；OpenMM 8.5.2、torch 2.12.0、numpy 2.4.3。181（kasuga01，2080 Ti）上 `jax.devices()` = `[CudaDevice(id=0)]` | `experiments/2026-12-03_cueq_probe/env_check.log` |
| NFS 冷启动：`jax.devices()` 137 s，`import cuequivariance_jax` 约 140 s（`cuequivariance` 119 s，其中 sympy 50 s；triton 10 s） | 同上，`env_check.importtime` |
| JAX 侧算子库只有两个：`cuequivariance_ops_jax/lib/libcue_ops_jax.so`（400 KB）与 `cuequivariance_ops/lib/libcue_ops.so`（104 MB） | `ls` |
| **FFI handler 以 C 符号导出**（`nm -D --defined-only`）：`execute_uniform_1d_cuda_handler`、`uniform_1d_cpu`、`indexed_linear_B/C`、`triangle_attention_cuda_fwd/bwd` 等；另有 `compile_uniform_1d_ctypes` | `nm -D` |
| Python 侧注册方式：`ffi.register_ffi_target(name, ffi.pycapsule(<ctypes 函数>), platform="CUDA")`，即 typed FFI（api_version 1）。目标名与符号：`uniform_1d_cuda` ← `execute_uniform_1d_cuda_handler`；`uniform_1d_cpu`（cpu）← `uniform_1d_cpu` | `cuequivariance_ops_jax/_common.py:49-71` |
| **CUDA lowering 在 trace 时调 `compile_uniform_1d_ctypes(...)` 得到一个 int64 `handle`，作为 FFI 属性写进 StableHLO**：`ffi_call("uniform_1d_cuda")(…, handle=, first_batch_size=, num_indices=)` | `cuequivariance_ops_jax/_uniform_1d.py:222-256, 356-427` |
| `compile_uniform_1d_ctypes` 的 argtypes：`char* name`、5 个 int64（math_dtype、operand_extent、num_inputs、num_outputs、num_indices），随后 14 组 `(int64*, int64 len)`（batch_sizes … path_coefficients）。Python 调用时还多传了一个尾参 `0`（argtypes 没登记，含义未知） | `_common.py:73-111`、`_uniform_1d.py:390-426` |
| `path_coefficients` 是 float64 按位看成 int64 传入 | `_uniform_1d.py:424` |
| `ldd libcue_ops_jax.so`：`libcue_ops.so => not found`（无 RPATH）；`ldd libcue_ops.so`：`libnvrtc.so.12`、`libcublas.so.12`、`libcublasLt.so.12` 都 not found，`libcuda.so.1` 系统有 | `ldd` |
| `segmented_polynomial` 的 `method` 必填：`naive`（纯 JAX，任何平台）、`uniform_1d`（CUDA，要求单一 uniform mode、每个算子内段形状一致）、`indexed_linear`（cuBLAS） | `cuequivariance_jax/segmented_polynomials/segmented_polynomial.py:57-175`、`cuequivariance_jax/SKILL.md` |
| 仓内 PJRT 头文件 API 0.114；`PJRT_Gpu_Register_Custom_Call_Args{function_name, api_version, handler_instantiate, handler_prepare, handler_initialize, handler_execute, traits}`，扩展版本 3；没有平台字段（注册到插件自己的平台） | `sdk/examples/jax_probe/third_party/xla/pjrt/c/pjrt_c_api_gpu_extension.h:28-57` |
| 现有导出遇到 custom_call 直接退出；`pjrt_util.h` 只遍历 Stream 扩展；模块 create 只做 `DeserializeAndLoad`（运行期不编译，4–11 ms） | `export.py:261`、`pjrt_util.h`、`jax_mlp_module.cpp:249-259`、`PLAN_2026-11-23_JAX_OPERATORS.md` §1 |
| **B2-0：当前单 plan 探针的 handle 跨进程可复现**。180 上两个独立导出进程均得 `handle=0`，plan 参数逐项相同；无 Python/JAX 的 C 程序分别回放两份 plan，均得 `handle_replay=0`，耗时 0.650872 s / 0.596282 s | `experiments/2026-12-03_cueq_probe/RESULTS.md`、`run180_{a,b}/` |
| **B1：两档容量的前向、VJP、力、等变性、有限差分与 lowering 全部通过**。kasuga01（2080 Ti，sm_75）上 `C=15837/46665`：能量差 1.755e-7，力差 1.230e-7，VJP 最大 2.711e-8；`naive32` 无 custom_call，`uniform_1d` 恰好一个 `uniform_1d_cuda`（api_version 1） | `experiments/2026-12-03_cueq_probe/RESULTS.md`、`run_b1_c{15837,46665}/` |
| **B2-1：前向/VJP 后端取证通过**。naive32 前向和 VJP 均无 custom_call；cueq32 前向恰好一个 `uniform_1d_cuda`（handle 0），VJP 也恰好一个 `uniform_1d_cuda`（handle 1），没有落回 naive | `experiments/2026-12-03_cueq_probe/RESULTS.md`、`run_b2_1/` |
| **B2-3：C++ 注册与独立 PJRT 编译通过**。实验副本 `pjrt_probe/` 回放 plan、`dlsym` handler、注册 `uniform_1d_cuda` 后，前向与 VJP MLIR 均成功序列化为 `.pjrt`（58408 / 74533 bytes，sm_75，PJRT 0.114）；无 meta、错库、错 handle、错符号四个负对照均按预期失败 | `experiments/2026-12-03_cueq_probe/RESULTS.md`、`run_b2_3_result.json` |
| **B2-4：干净 C++ 进程反序列化与执行通过**。donation 兼容的能量+力模型生成 78419 bytes `.pjrt`；实验模块在 `DeserializeAndLoad` 前注册 cueq，harness 通过 abi.module 执行 5 次：能量误差 1.755e-7，力误差 1.256e-7，噪声 0 / 4.098e-8；错 plan 路径按预期拒绝。harness 与模块无 JAX/Python 共享库依赖 | `experiments/2026-12-03_cueq_probe/RESULTS.md`、`run_b2_4_result.json` |

| **B2-2/B2-5：正式路径通过**。`export --custom-call-lib cueq` 导出的探针模型（边表由 OpenMM 邻居表动态传入，C=46665/C2=15837）经正式 jaxc、`JaxForce`、`libmolink_jax_mlp.so` 在 openmm_dev 的 OpenMM 进程中运行（不 import jax）：单点 2 个构型 ×3 Context、500 步闭环 5 帧，能量和力均满足 B1 判据（能量误差 ≤ 3.4e-7，力误差 ≤ 1.6e-7）。同一进程 7 次 create，只有首次回放 plan（2.02 s）和注册。nvrtc/cublas 复用了 OpenMM 已加载的那一份。三个负对照报错清楚。pair_mlp、DPA4 导出逐字节不变，运行期回归通过 | `experiments/2026-12-03_cueq_probe/RESULTS.md` B2-2/B2-5 节 |

| **B3 起步：MACE-OFF24 medium 整模（2026-12-04）**。用户 2026-12-03："来的 /home/ruigengji/MLP/mace里面 你找一个试试吧"。用 mace 自带转换器取 cue 原生布局的权重与 polynomial，在 JAX 中重写；FP64 与 mace torch 逐层一致（力差 1.4e-14 eV/Å）。FP32 经正式路径在 OpenMM 里运行，cueq/naive 两臂 7 帧都满足 B1 判据；2080 Ti 上交替计时 cueq 6.61、naive 38.31 ms/步；nsys 中 cuEquivariance kernel 占每步 34%。fulda 5090 A4 计时（2026-12-04）：cueq 1.914、纯 JAX 6.575、openmm-ml+mace-torch 26.80 ms/步；sm_120 首次 plan 编译约 100 s | `experiments/2026-12-03_mace_jax/RESULTS.md`、`experiments/2026-12-04_mace_fulda/RESULTS.md` |

由此，施工计划"未确认"里的第一条（handler 只能经 Python capsule 取到）**不成立**：C++ 里 `dlsym(execute_uniform_1d_cuda_handler)` 就能拿到。真正的难点曾是 §4 的 handle；B2-0 已在当前探针上判定走 H1。B1 已证明当前探针在 sm_75 上走 CUDA `uniform_1d`，数值与梯度判据全部通过；B2-1/B2-3 已证明前向和 VJP 的 C++ 注册、plan 回放与 PJRT 编译链路可走通；B2-4 已在干净 C++ 进程中完成反序列化与执行对拍。OpenMM 宿主接线留到正式路径。

## 3. 总体结构

```
构建期（openmm_dev_cueq，GPU 机器）                        运行期（openmm_dev 的 OpenMM 进程，不 import jax）
┌──────────────────────────────────────────┐            ┌──────────────────────────────────────────────┐
│ export.py --custom-call-lib cueq          │            │ jax_mlp 模块 create                              │
│  ├ 记录器包住 compile_uniform_1d_ctypes     │            │  1. 读 meta（format molink.jaxmlp/2）             │
│  │   → 每次调用的全部参数 + 导出时 handle     │  meta.json │  2. cueq_loader：预载 CUDA 库 → libcue_ops.so      │
│  ├ jit(...).lower() → model.mlir           │ ─────────▶ │     → libcue_ops_jax.so（RTLD_GLOBAL）            │
│  └ meta: custom_calls / preload / plans    │ model.mlir │  3. 在 primary context 下按序回放 plans → 新 handle │
│ jaxc（同样先 cueq_loader 注册目标）          │ model.pjrt │  4. PJRT 扩展 Gpu_Custom_Call 注册 FFI 目标         │
│  └ Compile → Serialize → model.pjrt        │            │  5a. H1：新 handle 与导出时相同 → DeserializeAndLoad│
└──────────────────────────────────────────┘            │  5b. H2：改写 model.mlir 的 handle → 进程内 Compile │
                                                         └──────────────────────────────────────────────┘
```

C++ 侧新增一个头文件 `cueq_loader.h`，jaxc 和模块共用，与 `pjrt_util.h` 的分工一样。

## 4. 核心难点：handle 跨进程

`uniform_1d_cuda` 的 handle 是 `compile_uniform_1d_ctypes` 在导出进程里返回的不透明 int64。若它是堆指针，换进程后就是悬空值，`.pjrt` 原样装载会在执行时读野指针。所以 MD 进程必须用同样的参数重新调一次 `compile_uniform_1d_ctypes`，再让可执行文件用上新 handle。两种做法：

| | H1：handle 可复现 | H2：改写 handle 后进程内编译 |
|---|---|---|
| 条件 | 两个新进程按同一顺序、同一参数调用，返回的 handle 完全相同（例如它是进程内注册表的序号或参数的确定性哈希） | 无条件 |
| 运行期做什么 | 回放 plans，核对新 handle 与 meta 记录相同，然后照旧 `DeserializeAndLoad` 预编译的 `.pjrt` | 回放 plans，把 `model.mlir` 里 `uniform_1d_cuda` 调用的 `handle = <旧> : i64` 换成新值，`PJRT_Client_Compile` 在进程内编译 |
| 代价 | 与现在一样（反序列化 ms 级），外加回放 plans 的时间 | 每次 create 多一次 XLA 编译（时长待 B2-0 实测） |
| 与现有原则 | 符合用户 2026-12-03 确认的口径：允许 cueq plan 编译，只禁止 XLA 整模 `Compile` | 需要 XLA 整模 `Compile`，**偏离**该原则，需要用户同意（§8） |

**取舍**：用 B2-0（§6）实测决定。可复现就走 H1；不可复现就停下报给用户，用户同意后才做 H2。H2 的代码只比 H1 多"文本替换 + Compile"两步（Compile 代码从 jaxc 抽到 `pjrt_util.h`），两条路共用 §5 其余部分。

**B2-0 结果（2026-12-03）**：当前单 plan 探针在两个独立导出进程和无 Python 的 C 回放进程中都得到 handle `0`，plan 参数逐项相同，故选定 **H1**。H2 当前不触发；正式实现仍保留逐 plan 核对，任何不一致都 fail closed。

H1 时，"新 handle 等于记录值"这一核对不是自设门槛：handle 不同就是悬空指针，执行一定出错，所以 create 必须报错，并写明哪个 plan、记录值和实得值。

另有一条备选（H3）：自写一个薄 FFI 封装库，把 plan 描述作为属性带进 HLO，由封装在 instantiate 阶段编 plan，execute 阶段转调 cue 的 handler。转调需要自造 `XLA_FFI_CallFrame`，依赖 XLA FFI 内部布局，脆弱。H1、H2 都不行时才考虑，本设计不展开。

## 5. 详细设计

### 5.1 探针模型（技术探针，不是自有模型）

自有模型还没定（§8），先用一个形状写明的最小模型，代表"边上的通道式张量积 + 散射求和"，这是等变 MLP 的主要开销。

| 项 | 取值 |
|---|---|
| 体系 | water306（306 原子，立方盒 1.5 nm，周期），与 `experiments/2026-11-19_dpa4_molink_run/water306_driver.py` 相同 |
| 边 | form = `edges`；容量两档：C = 15837（DPA4 压实 C2）、46665（306 原子全对容量），与施工计划 B1 一致；截断 `rcut_nm` 与 pair_mlp 导出物相同 |
| 节点特征 | `32x0e + 32x1o`，由原子种类嵌入得到；`mul_ir` 布局 |
| 边球谐 | `0e + 1o + 2e`（l ≤ 2），由单位位移向量算 |
| 张量积 | `cue.descriptors.channelwise_tensor_product(节点 irreps, 球谐 irreps, 输出 irreps)`，再 `squeeze_modes().flatten_coefficient_modes()` 化成单一 uniform mode（`SKILL.md` "Preparing polynomials for uniform_1d"）；输入索引取 sender，输出按 receiver 散射求和（`segmented_polynomial` 的 indices 参数） |
| 权重 | 每条边一组，由距离的径向基 + 2 层 MLP 生成；填充边（`counts` 之外）权重乘 0 |
| 读出 | 输出 irreps 只取 `0e` 部分 → 线性 → 节点能量 → 求和 |
| 精度 | 模型 FP32；`math_dtype = float32`；坐标路径沿用现有（float32 绝对坐标） |
| 两臂 | 同一个描述符，`method="naive"`（纯 JAX，无 custom_call）与 `method="uniform_1d"`；另有 `naive` + float64（x64）作参照 |
| 权重固定 | `PRNGKey(0)` 初始化后存成 `params.npz`，两臂、两档容量共用 |

实现放 `experiments/<开工日期>_cueq_probe/cueq_probe_model.py`，按 `molink.jaxmlp` 的 adapter 约定（`form_of`、`type_index`、`rcut_nm`、`globals`），这样不改导出器的 adapter 层就能导出。adapter 约定以 `export.py` 现有代码为准，开工时对照。

### 5.2 导出器 `molink/jaxmlp/export.py`

新增参数 `--custom-call-lib cueq`（可重复给，目前只认 `cueq`）。不给时行为与现在完全相同，`format` 仍写 `molink.jaxmlp/1`。

给了 `cueq` 时：

1. **记录器**：在 `jit().lower()` 之前，把 `cuequivariance_ops_jax._uniform_1d.library.compile_uniform_1d_ctypes` 换成一个包装函数：
   - **调用原函数前**，按 argtypes 复制参数：`name`（字符串）、5 个标量、14 组数组（按各自的 len 从指针读 int64）、尾参原值；
   - 再调原函数拿到 handle；
   - 把已复制的参数追加到 `plans` 列表，同时记下返回的 handle（`handle_at_export`）；
   - lower 结束后恢复原函数。
   - 必须先复制再调用：`_uniform_1d.py:397-424` 把多个临时 `np.array(...)` 的指针直接传进 ctypes，原函数返回后临时数组可能已释放，返回后再按指针读属于 use-after-free。
   前向和 VJP 的每个 `uniform_1d` 调用都会各编一次，按调用顺序全部记录。
2. **custom_call 放行**：把现在的"含 custom_call 就退出"改成：解析 StableHLO 里全部 `stablehlo.custom_call @<target>`，只放行声明库提供的目标（`cueq` → `uniform_1d_cuda`），其余目标照旧退出并列出名字。
3. **一致性**：`uniform_1d_cuda` 调用中出现的 handle 集合必须等于记录器记下的 `handle_at_export` 集合；不等就退出（说明 lowering 没走记录器，回放会缺 plan）。
4. **meta**（`format` = `molink.jaxmlp/2`，在 `/1` 字段之上新增）：

```json
{
  "format": "molink.jaxmlp/2",
  "custom_calls": [
    {"target": "uniform_1d_cuda", "api_version": 1, "symbol": "execute_uniform_1d_cuda_handler",
     "library": "<绝对路径>/cuequivariance_ops_jax/lib/libcue_ops_jax.so"}
  ],
  "preload": ["<…>/nvidia/cuda_nvrtc/lib/libnvrtc.so.12", "<…>/nvidia/cublas/lib/libcublasLt.so.12",
              "<…>/nvidia/cublas/lib/libcublas.so.12", "<…>/cuequivariance_ops/lib/libcue_ops.so"],
  "cueq_plans": [
    {"name": "...", "scalars": [math_dtype, operand_extent, num_inputs, num_outputs, num_indices],
     "arrays": {"batch_sizes": [...], "...": [...], "path_coefficients": [...]},
     "tail": 0, "handle_at_export": 1234567}
  ],
  "handle_mode": null,
  "versions": {"jax": "0.11.1", "cuequivariance": "0.10.0", "cuequivariance_ops_jax": "0.10.0"}
}
```

   - 路径在导出进程里由 `importlib.metadata` 和已加载库（`/proc/self/maps`）取绝对路径，不手写；
   - 数组按 14 个名字分开存，便于对照；`path_coefficients` 存 int64 位模式（JSON 整数精确）；
   - `handle_mode` 由 B2-0 结果决定后填 `"stable"`（H1）或 `"rewrite"`（H2）；导出器默认写 `null`，模块见 `null` 报错要求指定。

5. **CPU 参照**：现有 `--eval-pos` 产出 `cpu_ref_*.npz` 的流程不变；cueq 模型在 CPU 上用 `naive` 臂算参照（`uniform_1d` 只有 CUDA lowering 会产生 handle）。

导出必须在有 GPU 的机器上、`openmm_dev_cueq` 里跑：CUDA lowering 会调 `compile_uniform_1d_ctypes`，它可能要 NVRTC 和设备（未核）。lower 时显式指定 CUDA 平台。

### 5.3 运行库装载 `sdk/examples/jax_probe/cueq_loader.h`（新文件，jaxc 与模块共用）

```cpp
namespace cueq {
struct Lib { void* ops = nullptr; void* ops_jax = nullptr; std::vector<std::string> resolved; };
// 1) preload：逐个看同 SONAME 是否已在进程里（dlopen(soname, RTLD_NOLOAD)）；已在就复用，不在就按 meta 绝对路径 dlopen(RTLD_NOW|RTLD_GLOBAL)
// 2) dlopen libcue_ops_jax.so（RTLD_NOW|RTLD_GLOBAL）
// 3) resolved 记下每个库实际来自哪个文件（dladdr），create 的 verbose 日志打印
Lib load(const std::vector<std::string>& preload, const std::string& ops_jax);
// 按 meta.cueq_plans 顺序调 compile_uniform_1d_ctypes，返回新 handle；调用前把指定 CUcontext 设为当前
std::vector<int64_t> replay(const Lib&, const std::vector<Plan>&, CUcontext ctx);
// 经 PJRT 扩展注册：handler_execute = dlsym(symbol)，instantiate/prepare/initialize = nullptr，api_version = 1，traits = 0
// 进程内同名目标只注册一次（静态集合）
void register_targets(const PJRT_Api*, const Lib&, const std::vector<CustomCall>&);
}
```

要点：

- **CUDA 库来源**：用 `openmm_dev_cueq` 里 pip 装的 nvidia wheel（与 cue 库同一环境、同一套版本）。预载前先查同 SONAME 是否已加载，避免同一进程里出现两份 `libcublas.so.12`。
- **PJRT 插件用 `openmm_dev_cueq` 环境内实际可 `dlopen` 的 `jax_plugins/xla_cuda12/xla_cuda_plugin.so`**（由 `jax-cuda12-pjrt` 0.11.1 提供；用户选择的是 `openmm_dev_cueq` 的 CUDA PJRT 路线）。`jax_cuda12_plugin/cuda_plugin_extension.so` 不导出 `GetPjrtApi`，不是可直接交给 `jaxc` 的插件。理由：插件、cue 库、nvidia 库出自同一环境，版本一致。代价：这次构建的 `.pjrt` 只配这个插件，与 pair_mlp 现有导出物各用各的。B2-3 实测该插件 PJRT API 为 0.114。
- **回放时的 context**：plan 若在 `compile_uniform_1d_ctypes` 时就把 kernel 模块装进当前 context，那这个 context 必须是 PJRT 执行用的 primary context（生产开 shim 时 OpenMM 的 context 就是它）。所以回放在 `cuCtxSetCurrent(primary)` 下做。kernel 是编 plan 时装还是首次执行时装，未核，按严格的那种设计。
- **注册时机**：jaxc 在 `PJRT_Client_Compile` 前，模块在 `DeserializeAndLoad`（或 H2 的 Compile）前。XLA 在编译和装载时按名字查 handler，查不到会报错。
- **扩展查找**：`pjrt_util.h` 的扩展遍历增加 `PJRT_Extension_Type_Gpu_Custom_Call`，存进 `Api::gpu_custom_call`；可选，不存在时只有 cueq 路径报错，pair_mlp 等不受影响。

### 5.4 `jaxc.cpp`

- 用法新增可选第 5 个参数 `meta.json`：`jaxc plugin.so model.mlir compile_options.pb out.pjrt [meta.json]`。不给时与现在完全相同。
- 给了且 `format` 为 `/2`：`cueq::load` → `cueq::replay`（CUDA context 用 `cuDevicePrimaryCtxRetain(0)`）→ `cueq::register_targets`，再 Compile。
- jaxc 回放得到的 handle 和导出时的不同也没关系：编译不执行，handle 只是常量。
- `<out>.pjrt.json` 增加 `custom_calls` 目标名和 cue 库路径。

### 5.5 模块 `sdk/modules/jax_mlp/jax_mlp_module.cpp`

create 顺序（新增部分加 ★）：

1. 读 meta；`format` 接受 `/1` 与 `/2`，其余照旧报错。
2. 现有：签名、globals、容量、架构核对，分配设备缓冲。
3. `pjrtu::load(plugin)`、`client_create`、`device_for_ordinal`。
4. ★ `format == /2`：`cueq::load(meta.preload, custom_calls[].library)` → `cueq::replay(…, m->primary)` → `cueq::register_targets`。
5. ★ 按 `handle_mode`：
   - `"stable"`：逐个比较新 handle 与 `handle_at_export`，不同就报错（写明第几个 plan 的 name、记录值、实得值，并提示改用 `rewrite`），相同则照旧 `DeserializeAndLoad(model.pjrt)`；
   - `"rewrite"`：读 `model.mlir`（实例配置新增可选键 `"mlir"`，缺省取 meta 同目录），对每个 plan 把 `handle = <旧> : i64` 换成新值，每个旧值必须恰好命中它在导出时出现的次数；然后 `pjrtu::compile_mlir`（从 jaxc 抽出的函数）。
6. 其余（stream、event、shim 提示）不变。

报错要求（施工计划 B2 第 4 步）：缺库写库路径和 `dlerror()`；缺符号写符号名和库；目标未注册写目标名；插件没有 Gpu_Custom_Call 扩展写插件路径和 API 版本。

`MOLINK_JAX_PROBE_VERBOSE` 打开时，create 额外打印：每个预载库的实际文件、plan 数、每个 plan 的回放耗时、handle_mode、注册的目标名。

### 5.6 Python 侧装载入口

`molink/forces/manifests/jax_mlp.yaml` 的 builder 和实例配置只透传 `plugin` / `executable` / `meta`，新增可选 `mlir`；MD 进程仍不 import jax（验收时断言 `'jax' not in sys.modules`）。

### 5.7 精度

与施工计划一致：OpenMM CUDA `mixed`，模型 FP32，`math_dtype=float32`。`uniform_1d` 的散射求和若用原子加，GPU 上运行间不逐位相同，B1 判据里的"重复噪声"就来自这里，按实测取。

## 6. 施工步骤与验收

机器分工照施工计划：CPU 取证在 181；GPU 正确性冒烟在 180（`openmm_dev_cueq` 经 NFS 可见，冷启动约 5 分钟，计入耗时）；计时和 nsys 在 fulda，先交计划表、先问 openmm-ES。每步通过后写 `.commit_drafts/`，不跑 git。

| 步 | 内容 | 机器 | 通过条件 | 不通过时 |
|---|---|---|---|---|
| **B0 余项** | 记驱动版本（`nvidia-smi`）、ops `.so` 路径、`ldd`（§2 已有 ldd，补驱动和 nvidia wheel 目录清单）写进 RESULTS | 181，只读 | 记全 | — |
| **B2-0 handle 判定（已通过，H1）** | ① 写一个最小 `uniform_1d` 调用（§5.1 的张量积，C = 15837），开记录器 lower，两次独立进程各记一次 handle；② 写 C 小程序（不链接 jax）：初始化并绑定 CUDA primary context，dlopen 预载库与 `libcue_ops_jax.so`，读 ① 的 plans 回放，打印 handle 和耗时 | 180 GPU，`openmm_dev_cueq`；C 程序用系统编译器 | 得出 handle 是否跨进程相同；C 程序能在无 Python 进程里成功回放 | C 程序回放失败：停，报缺的库/符号与命令原文。handle 不同：报用户，问是否接受 H2 |
| **B1 算子与梯度（已通过）** | 施工计划 B1 第 1–6 步原样，两臂为 `naive` / `uniform_1d`，参照为 `naive` float64；两档容量 `15837/46665` | kasuga01 2080 Ti（用户确认替代 180） | 计划 B1 判据全部通过；`naive32` 无 custom_call，`uniform_1d` 恰好一个 `uniform_1d_cuda` | 停在越界项，报数值 |
| **B2-1 lowering 取证（已通过）** | 列出两臂 StableHLO 的全部 custom_call 目标名、`api_version`、backend_config 键；`naive` 臂应无 custom_call | kasuga01 2080 Ti | naive32 前向/VJP 均无 custom_call；cueq32 前向/VJP 各恰好一个 `uniform_1d_cuda`（handle 0/1） | 停，列目标 |
| **B2-2 导出器（已通过）** | §5.2；回归：不加 `--custom-call-lib` 时，pair_mlp 的 `model.mlir` 与改动前逐字节相同 | 180 | 回归逐字节相同；cueq 导出 meta 与 B2-0 的 plans 一致 | 停 |
| **B2-3 jaxc（已通过）** | §5.3、§5.4；独立探针目录编 `cueq_loader.h` + 改过的 jaxc（复制 `sdk/examples/jax_probe` 到实验目录，不改原件） | kasuga01 2080 Ti | 前向/VJP 均生成 `.pjrt`；无 meta、错库、错 handle、错符号均按预期失败 | 报 PJRT 原始错误 |
| **B2-4 进程内装载（探针，已通过）** | 复制的 `jax_probe_module` 在 `DeserializeAndLoad` 前注册 cueq；干净 C++ 进程通过 abi.module 执行 donation 兼容模型，对 B1 参照 | kasuga01 2080 Ti | 能量、力按 B1 判据；无 JAX/Python 共享库依赖；错 plan 路径按预期拒绝 | 停 |
| **B2-5 并入正式路径（已通过）** | 用户 2026-12-03"修一下 然后 继续 补一补"后改 `export.py`、`pjrt_util.h`、`jaxc.cpp`、`jax_mlp_module.cpp`，新增 `cueq_loader.h` | 180 | 施工计划 B2 第 5 步三项（正确性、错库报错、pair_mlp 与 DPA4 回归） | 停 |
| **B3（已做，2026-12-04）** | 施工计划 B3 原样（fulda nsys + 整模两臂计时，A4 协议）；整模用 MACE-OFF24 medium（用户："来的 /home/ruigengji/MLP/mace里面 你找一个试试吧"），另加 openmm-ml + mace-torch 臂 | fulda，计划表经用户"跑" | cueq 1.914 / 纯 JAX 6.575 / mace-torch 26.80 ms/步，三臂正确性通过；nsys 确认 cue kernel（`experiments/2026-12-04_mace_fulda/RESULTS.md`） | — |

B2-0 排在 B1 前面：它决定整条路能不能走、走哪条，只要几分钟，数值对拍不受它影响。

## 7. 改动文件清单

| 文件 | 改动 | 何时 |
|---|---|---|
| `experiments/<日期>_cueq_probe/`（新） | 探针模型、记录器脚本、C 回放程序、复制的 jax_probe、RESULTS.md | B2-0 起 |
| `molink/jaxmlp/export.py` | `--custom-call-lib`、记录器、custom_call 放行、meta `/2` | B2-5（用户同意后） |
| `sdk/examples/jax_probe/cueq_loader.h`（新） | §5.3 | B2-5 |
| `sdk/examples/jax_probe/pjrt_util.h` | 遍历 Gpu_Custom_Call 扩展；抽出 `compile_mlir`（H2 才需要） | B2-5 |
| `sdk/examples/jax_probe/jaxc.cpp` | 可选 meta 参数 | B2-5 |
| `sdk/modules/jax_mlp/jax_mlp_module.cpp` | create 第 4、5 步 | B2-5 |
| `molink/forces/manifests/jax_mlp.yaml` | 透传可选 `mlir` | B2-5，仅 H2 |
| 文档 | 本文、施工计划 B 节进度、`docs/INDEX.md` | 每步 |

## 8. 待用户决定

（目前没有待决项。）

已定：
- 整模模型：用户 2026-12-03 说"来的 /home/ruigengji/MLP/mace里面 你找一个试试吧"，选了 `MACE-OFF24_medium.model`（目录里最小，有机力场，覆盖 H、O，能直接用 water306）。
- 运行期必设 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`，写在运行脚本里，不写进代码（用户 2026-12-04："写脚本但是务必文档提示之后所有人"）。
- fulda 上 cue 运行库用本地盘副本 `/home/cyanus/molink_rt/`（用户 2026-12-04 同意复制）。
- PJRT 插件改用 `openmm_dev_cueq` 的 CUDA PJRT 路线（用户 2026-12-03 确认）；实际加载 `jax_plugins/xla_cuda12/xla_cuda_plugin.so`（`jax-cuda12-pjrt` 0.11.1，PJRT API 0.114）。
- B2-0 当前探针 handle 可复现，走 H1；H2 不触发。若后续模型出现 handle 不一致，再就 XLA 整模编译征得用户同意。

## 9. 未确认（Claude 推断）

- handle 是不是堆指针：当前探针两次独立导出和无 Python C 回放均返回 `0`，表现为可复现的进程内序号/标识，不是不可复现堆指针；B2-0 结果见 `experiments/2026-12-03_cueq_probe/RESULTS.md`。后续模型仍需逐 plan 核对。
- `compile_uniform_1d_ctypes` 是否需要 GPU、NVRTC、当前 context：B2-0 的无 Python C 程序在初始化 CUDA primary context 后成功回放，证明当前探针需要可用的 CUDA 环境；是否在编 plan 时就把 kernel 装进 context 仍未测，§5.3 继续按最严的情况设计。
- handle 的分配方式（2026-12-03 补测）：按 plan 参数去重，按首次编译顺序编号；去重时不看 `batch_sizes`（只有 C2 不同的两个模型共用 handle 0/1）。同一进程先后加载 plan 结构不同的两个模型（如 FP32 与 FP64），后加载的会因 handle 错位在 create 时报错，已在跑的模型不受影响；要支持这种情况需要 H2。见 RESULTS.md 的补测节。
- 尾参 `0` 的含义（argtypes 没登记）：没查。回放原值照传。
- `uniform_1d` 的 VJP 是否也全走 `uniform_1d_cuda`：B2-1 已证明 VJP 恰好一个 `uniform_1d_cuda` 反向 custom_call（handle 1），没有落回 naive。新进程必须按导出顺序先回放前向 plan（handle 0）再回放 VJP plan（handle 1）。
- `execute_uniform_1d_cuda_handler` 是否为标准 `XLA_FFI_Handler` 签名：B2-3 已由 C++ `dlsym` 取得并通过 PJRT `Gpu_Custom_Call` 注册，前向/VJP 均编译通过；B2-4 已在干净 C++ 进程中实际执行成功，证明当前签名、注册与 handle 回放方式可用。
- sm_75（2080 Ti）上 `uniform_1d` 是否可用：B1 已证明可用，StableHLO 中恰好一个 `uniform_1d_cuda` custom_call，未回退到非 CUDA 实现；性能见 B3（2080 Ti 上 cueq 6.61 / 纯 JAX 38.31 ms/步，`experiments/2026-12-03_mace_jax/RESULTS.md`）。
- 两份 0.11.1 插件（openmm_dev 的 `xla_cuda12` 与 `openmm_dev_cueq` 的 `jax_plugins/xla_cuda12/xla_cuda_plugin.so`）是否同一构建：没核；B2-3 已确认后者 PJRT API 0.114 可用于当前 cueq 编译。
