# cuEquivariance 路线 B：B2-0 handle 判定与 B1 算子/梯度验收

2026-12-03（JST）。环境：`/home/ruigengji/miniforge3/envs/openmm_dev_cueq`，只读使用，未安装、卸载或升级包。

- B2-0：180（2080 Ti，驱动 620.70.06）。
- B1：用户确认改用 kasuga01（2080 Ti，驱动 580.196.07）；180 当时显存被既有任务占满，保持不动。

## 结论

**B2-0 通过，当前探针走 H1。**

- 两个独立 Python 导出进程对同一 `uniform_1d` plan 都返回 `handle_at_export = 0`。
- 两个 plan 的录制参数逐项相同。
- 不链接 JAX/Python 的 C 程序分别回放两份 plan，都返回 `handle_replay = 0`。
- C 程序 `ldd` 只显示 `libc` 和动态加载器；CUDA、cuEquivariance 库均由 `dlopen` 在运行期加载。
- 回放耗时：`run180_a` 0.650872 s，`run180_b` 0.596282 s（含首次 plan 编译；进程启动和 `dlopen` 不计入这两项）。

因此本探针不需要 H2 的 MLIR handle 改写与 XLA 整模编译。该结论只覆盖当前单 plan 探针；正式模块仍必须逐 plan 核对回放 handle，不一致就 fail closed。

## 探针

- 张量积：`channelwise_tensor_product(32x0e + 32x1o, 0e + 1o + 2e, 32x0e + 32x1o)`。
- `method="uniform_1d"`，`math_dtype="float32"`。
- 306 个节点，边容量 `C = 15837`。
- 输入索引取 sender，输出按 receiver 散射。
- 记录器在调用 `compile_uniform_1d_ctypes` **前**复制 14 组 int64 数组，避免 `_uniform_1d.py` 临时数组释放后读指针。
- 录制结果：1 个 plan，21 条 path，StableHLO 中 `stablehlo.custom_call @uniform_1d_cuda` 出现 1 次。

## 命令

```bash
ssh canna@192.168.0.180 \
  'bash /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/run_b2_0_180.sh'
```

脚本依次执行：

```bash
JAX_PLATFORMS=cuda /home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python \
  /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/b2_0_probe.py \
  --out /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/run180_a \
  --capacity 15837

JAX_PLATFORMS=cuda /home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python \
  /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/b2_0_probe.py \
  --out /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/run180_b \
  --capacity 15837

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -o /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/cueq_replay_180 \
  /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/cueq_replay.c -ldl

/home/ruigengji/molink/experiments/2026-12-03_cueq_probe/cueq_replay_180 \
  /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/run180_a/plans.txt

/home/ruigengji/molink/experiments/2026-12-03_cueq_probe/cueq_replay_180 \
  /home/ruigengji/molink/experiments/2026-12-03_cueq_probe/run180_b/plans.txt
```

## 原始结果

### 独立导出进程 A

```text
recorded plan 1: name=b2_0_channelwise_tensor_product handle=0
lower_seconds: 0.8548227560240775
custom_call_uniform_1d_cuda: 1
```

### 独立导出进程 B

```text
recorded plan 1: name=b2_0_channelwise_tensor_product handle=0
lower_seconds: 0.5607144050300121
custom_call_uniform_1d_cuda: 1
```

### 无 Python C 回放 A

```text
plan 0 name=b2_0_channelwise_tensor_product handle_at_export=0 handle_replay=0 replay_seconds=0.650872
```

### 无 Python C 回放 B

```text
plan 0 name=b2_0_channelwise_tensor_product handle_at_export=0 handle_replay=0 replay_seconds=0.596282
```

### 参数一致性

```text
plans_equal True
preload_equal True
ops_jax_equal True
handles_a [0]
handles_b [0]
```

## 产物

- `b2_0_probe.py`：探针与 compile 参数记录器。
- `cueq_replay.c`：无 Python/JAX 的 C 回放程序。
- `run_b2_0_180.sh`：180 上的一次性复现脚本。
- `run180_a/`、`run180_b/`：两次独立导出与回放的 `plans.json`、`plans.txt`、`model.mlir` 和日志。

## B1 算子与梯度（kasuga01，2080 Ti）

**B1 通过。** 两档容量 `C = 15837 / 46665` 的 `forward energy`、`forward output`、`force`、`VJP`、`equivariance`、`finite difference`、`lowering target` 全部通过。

### 探针与三臂

- water306 MD 后构型，周期立方盒 1.5 nm，截断 0.5 nm；7263 个无序对、14526 条有向边，其余槽位按 padding 处理。
- 张量积：`channelwise_tensor_product(32x0e + 32x1o, 0e + 1o + 2e, 32x0e + 32x1o)`，21 条 path。
- 权重：距离径向基 + 2 层 MLP，`PRNGKey(0)` 固定参数存于 `params.npz`。
- 三臂：`naive FP64` 参照、`naive FP32`、`uniform_1d FP32`。
- 每臂重复 5 次估计噪声；有限差分检查前 18 个坐标分量，`h = 1e-5 nm`。

### 命令

```bash
bash experiments/2026-12-03_cueq_probe/run_b1_local.sh
```

脚本对两档容量分别执行：

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda \
  /home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python \
  experiments/2026-12-03_cueq_probe/b1_probe.py \
  --out experiments/2026-12-03_cueq_probe/run_b1_c15837 \
  --capacity 15837 --repeats 5
```

### 结果

| 检查 | C = 15837 | C = 46665 | 判据 |
|---|---:|---:|---|
| 能量 `cueq32 − ref64` | 1.755e-7 | 1.755e-7 | ≤ 2·max(`naive32 − ref64`, noise) |
| `naive32 − ref64` 能量 | 1.755e-7 | 1.755e-7 | 基线 |
| 输出 `cueq32 − ref64` | 6.539e-8 | 6.539e-8 | ≤ 2·max(`naive32 − ref64`, noise) |
| 力 `cueq32 − ref64` | 1.230e-7 | 1.230e-7 | ≤ 2·max(`naive32 − ref64`, noise) |
| 力 `naive32 − ref64` | 1.302e-7 | 1.284e-7 | 基线 |
| VJP `cueq32 − ref64`（weights/nodes/harmonics） | 1.714e-8 / 2.711e-8 / 9.382e-10 | 1.714e-8 / 2.236e-8 / 9.382e-10 | ≤ 2·max(`naive32 − ref64`, noise) |
| 等变性 `cueq32` | 1.373e-4 | 5.188e-3 | ≤ 2·`naive32` |
| 等变性 `naive32` | 2.899e-4 | 5.371e-3 | 基线 |
| 有限差分最大误差 | 1.180e-9 | 1.180e-9 | ≤ 1e-5 |

重复噪声：能量 0；力最大 4.470e-8；输出最大 5.960e-8；VJP 最大 2.980e-8。

### Lowering 后端

- `naive32`：0 个 `stablehlo.custom_call`。
- `cueq32`：恰好 1 个 `stablehlo.custom_call @uniform_1d_cuda`，`api_version = 1`。
- `backend_config`：`first_batch_size = 15837/46665`、`handle = 0`、`num_indices = 2`。
- sm_75（2080 Ti）上没有回退到非 CUDA 实现。

### B1 产物

- `b1_probe.py`：三臂探针与判据。
- `run_b1_local.sh`：kasuga01 复现脚本。
- `run_b1_c15837/`、`run_b1_c46665/`：`result.json`、`run.log`、`model_naive32.mlir`、`model_cueq32.mlir`。
- `params.npz`：固定参数。

## B2-1 lowering 与 VJP 后端取证（kasuga01，2080 Ti）

**B2-1 通过。**

| 路径 | custom_call | api_version | handle | backend_config |
|---|---|---:|---:|---|
| naive32 forward | 0 | — | — | — |
| naive32 VJP | 0 | — | — | — |
| cueq32 forward | 1 × `uniform_1d_cuda` | 1 | 0 | `first_batch_size=15837`、`num_indices=2` |
| cueq32 VJP | 1 × `uniform_1d_cuda` | 1 | 1 | `first_batch_size=15837`、`num_indices=2` |

VJP 没有落回 naive，而是恰好一个 `uniform_1d_cuda` 反向 custom_call。VJP plan 的导出 handle 是 `1`，因为同一导出进程先编译了 handle `0` 的前向 plan；新进程回放 VJP 时必须按顺序先回放前向 plan，再回放 VJP plan，才能复现 `0 → 1`。

命令：

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda \
  /home/ruigengji/miniforge3/envs/openmm_dev_cueq/bin/python \
  experiments/2026-12-03_cueq_probe/b2_1_lowering.py \
  --out experiments/2026-12-03_cueq_probe/run_b2_1 --capacity 15837
```

产物：`run_b2_1/result.json`、四份 MLIR、`cueq32_forward.plans.txt`、`cueq32_vjp.plans.txt`、`cueq32_forward_plus_vjp.plans.txt`。

## B2-3 独立 PJRT 编译探针（kasuga01，2080 Ti）

**B2-3 通过。** 实验副本 `pjrt_probe/` 不改 `sdk/examples/jax_probe/` 原件。

实现：

- `pjrt_util.h` 增加 `Gpu_Custom_Call` 扩展查找。
- 新增 `cueq_loader.h`：解析 plan 记录、按序 `dlopen` 预载库与 `libcue_ops_jax.so`、初始化 CUDA primary context、回放 `compile_uniform_1d_ctypes`、`dlsym` handler、通过 PJRT 扩展注册 `uniform_1d_cuda`。
- `jaxc.cpp` 增加可选第 5 个参数 `cueq_plans.txt`；不给时保持原行为。
- `.pjrt.json` 在 cueq 路径写入 `handle_mode="stable"` 与 `custom_calls` 目标、符号和库路径。

命令：

```bash
bash experiments/2026-12-03_cueq_probe/run_b2_3.sh
```

正向结果：

```text
forward: plan 0 handle_at_export=0 handle_replay=0
wrote model.pjrt (58408 bytes), sm_75, PJRT 0.114

VJP: plan 0 handle_at_export=0 handle_replay=0
     plan 1 handle_at_export=1 handle_replay=1
wrote model.pjrt (74533 bytes), sm_75, PJRT 0.114
```

负对照全部按预期失败（退出码均为 1）：

| 用例 | 实际报错 |
|---|---|
| 不给 plan/meta | `No FFI handler registered for uniform_1d_cuda on a platform CUDA` |
| 错库路径 | `dlopen /nonexistent/libcue_dependency.so failed: ... No such file or directory` |
| 错 handle | `cueq handle mismatch for plan 0: exported 1, replayed 0` |
| 错 ops 库 | `dlsym compile_uniform_1d_ctypes failed: ... undefined symbol` |

汇总：`run_b2_3_result.json` 的 `pass: true`。B2-3 证明 C++ 侧注册与编译链路可走通；真正的反序列化与执行留到 B2-4。

## B2-4 干净进程反序列化与执行（kasuga01，2080 Ti）

**B2-4 通过。** 本轮用干净 C++ 进程通过 `abi.module` 接口加载实验模块，验证 `create → bind_buffers → enqueue → destroy` 与 PJRT 反序列化/执行；进程无 Python/JAX。OpenMM 宿主接线不在本探针步内。

### 模型与模块

- `b2_4_export.py` 导出 donation 兼容签名：
  - 输入：`pos f32[306,3]`、空 `pairs i32[0,2]`、未使用 `params f32[2]`、`forces_in f32[306,3]`、`energy_in f64[1]`
  - 输出：`forces f32[306,3]`、`energy f64[1]`
  - `forces_in` / `energy_in`  donate 给输出，模块可直接写宿主缓冲。
- StableHLO 含 2 个 `uniform_1d_cuda` custom_call，对应前向/VJP plan handle `0/1`。
- `jaxc_cueq` 生成 `model.pjrt`：78419 bytes，sm_75，PJRT 0.114。
- 实验模块 `jax_probe_module.cpp` 在 `DeserializeAndLoad` 前读取 `cueq_plans`，完成库装载、plan 回放和 `uniform_1d_cuda` 注册。

### 命令

```bash
bash experiments/2026-12-03_cueq_probe/run_b2_4.sh
```

脚本构建模块与 C++ harness，然后执行：

```bash
b2_4_harness libmolink_jax_probe_cueq.so xla_cuda_plugin.so \
  run_b2_4_model run_b2_4 5
```

### 结果

```text
plan 0 handle_at_export=0 handle_replay=0
plan 1 handle_at_export=1 handle_replay=1
B2-4 pass=1 energy_error=1.75523e-07 force_error=1.25578e-07
noise_e=0 noise_f=4.09782e-08
```

判据与 B1 同形：

- 能量：`|E − E_ref| ≤ 2·max(|E_naive32 − E_ref|, noise)`
- 力：`max|F − F_ref| ≤ 2·max(max|F_naive32 − F_ref|, noise)`

错 plan 路径负对照：

```text
bad_plans status=1 error=cannot open cueq record .../does_not_exist.plans.txt
```

`ldd` 检查 harness 与模块均无 `libjax` / `libpython` 共享库依赖。汇总：`run_b2_4_result.json` 的 `pass: true`。

### B2-4 产物

- `b2_4_export.py`：donation 兼容模型与参照导出。
- `b2_4_harness.cpp`：干净 C++ 进程的 abi.module/PJRT 执行 harness。
- `run_b2_4.sh`：构建、执行与负对照脚本。
- `run_b2_4_model/`：`model.mlir`、`plans.txt`、`model.pjrt`、`weights.bin`、`reference.bin/npz`。
- `run_b2_4/`、`run_b2_4_bad_plans/`：执行结果、力与日志。

## 下一步（已完成，2026-12-03 晚）

H1 已由 B2-0 判定，B1、B2-1、B2-3、B2-4 已通过。下一步是 **B2-2 导出器与 B2-5 正式路径接入**；接入前先把改动清单交用户确认。H2 当前不触发。

> 后续：用户看过验收报告后说"那么你 修一下 然后 继续 补一补"，B2-2/B2-5 已完成，见下文同名一节。

## 验收复核（2026-12-03 晚，kasuga01 2080 Ti）

用户 2026-12-03："好了给项目补了大量代码 你自己验收一下"。只复跑了不需要启动 Python/JAX 的两项，输出在 `accept_review_20261203/`，原有证据目录没有改动。

- **B2-4 原样复跑**：用现有 `b2_4_harness` 和模块，命令同上节，输出写到 `accept_review_20261203/b2_4/`。结果 `pass=1`：能量误差 1.75523e-7（与原记录逐位相同），力误差 1.2743e-7（判据上限 2×max(1.26468e-7, 3.72529e-8)），噪声分别为 0 和 3.72529e-8。整个进程墙钟 3.83 s，其中 plan 回放 1.65 s + 0.75 s。
- **同一进程重复回放**：把 `run_b2_4_model/plans.txt` 的两个 plan 复制一遍，用 `cueq_replay` 依次回放 4 个 plan。handle 依次为 `0, 1, 0, 1`；第二轮耗时 34 µs / 18 µs。说明 cue 按 plan 参数去重，handle 是去重表中按首次出现顺序分配的下标。`accept_review_20261203/replay_twice.log`。
  - 由此可知：同一进程重复 create **同一个**模型时 H1 核对能通过。如果同一进程先装了另一个含 `uniform_1d` 的模型，后装模型的 handle 会错位，`load_and_replay` 会报 mismatch。这种情况尚未实测。
- 所有二进制都比对应源码新；`cueq_replay.c` 用 `-Werror` 重新编译通过。

审查记录（推进 B2-5 前需处理，本次未改代码）：

1. `b2_4_export.py` 把 sender/receiver/mask 按参考构型作为常量编进模型，`pairs` 输入为空。因此 B2-4 只验证了导出构型上的单点求值，没有覆盖随坐标更新的边表。正式路径需要接 `jax_mlp` 的 `edges` 输入。
2. `cueq_loader.h` 的回放固定使用 device 0 的 primary context，而模块本身用的是宿主设备 `m->cudev`。多卡且宿主不在 0 号卡时，plan 会建在错误的设备上。
3. 设计稿 §5.3 要求预载前用 `RTLD_NOLOAD` 按 SONAME 复用进程内已加载的库；`cueq_loader.h` 没有实现，现在是直接按绝对路径 `dlopen`。在 OpenMM 进程里，可能出现两份 `libnvrtc.so.12`。B2-4 harness 不是 OpenMM 进程，没有覆盖这一点。
4. 每次 create 都会调用 `register_uniform_1d`，设计稿要求的"同名目标只注册一次"没有实现。同一进程重复 create 时 PJRT 是否接受重复注册，尚未实测。

## B2-2 导出器与 B2-5 正式路径接入（2026-12-03 晚，kasuga01 2080 Ti）

用户 2026-12-03（看完上节验收报告后）："那么你 修一下 然后 继续 补一补"。按此修好上节记录的问题，并接着完成 B2-2、B2-5。所有环境都只读使用。

**结论：通过。** cueq 探针模型走正式路径（`molink.jaxmlp.export --custom-call-lib cueq` → 正式 `jaxc` → `JaxForce` / MOLINKForce / `libmolink_jax_mlp.so`），在 openmm_dev 的 OpenMM 进程里运行。边表取自 OpenMM 邻居表，单点和 500 步闭环共 7 帧，能量和力全部满足 B1 判据；进程里没有 import jax。pair_mlp 与 DPA4（`/1` 格式）的导出逐字节不变，运行期回归也通过。

### 上节审查记录的处理

| # | 问题 | 处理 | 证据 |
|---|---|---|---|
| 1 | B2-4 的边表写死 | 新增适配器 `cueq_probe_model.py`（模型与参数同 B1），按 `molink.jaxmlp` 按边形式导出，边表由 OpenMM 邻居表动态传入（C=46665，C2=15837） | 闭环 5 帧的截断内对数为 7119–7274，每帧不同，全部通过 |
| 2 | 回放固定在 0 号卡 | 正式 `cueq_loader.h` 的 `load_and_replay(path, device, verbose)` 改为在调用方设备的 primary context 下回放，结束后恢复原来的 context；模块传入 `m->cudev` | 本机只有一张卡，多卡情形**未实测** |
| 3 | 没有用 `RTLD_NOLOAD` 去重 | 先按文件名用 `RTLD_NOLOAD\|RTLD_GLOBAL` 查找进程里已加载的同名库，找到就复用 | OpenMM 进程里 nvrtc、cublasLt、cublas 都复用了 OpenMM 已加载的 `openmm_dev/lib` 那一份（`[cueq] reuse`），只额外装了两份 cue 库 |
| 4 | 重复注册 | 同一 `PJRT_Api` 只注册一次 | 同一进程 7 次 create：第 1 次 `registered`，后 6 次 `already registered`，每次回放 handle 都是 0/1 |

实验副本 `pjrt_probe/` 保持原样，作为 B2-3/B2-4 的记录；修复都做在转正后的正式文件里。

### 改动的正式文件

- `molink/jaxmlp/export.py`：新增 `--custom-call-lib cueq`。lower 期间记录 plan；只放行 `uniform_1d_cuda`，其他 custom_call 照旧退出；核对 HLO 中的 handle 集合等于记录到的集合；meta 写 `molink.jaxmlp/2`（`custom_calls`、`preload`、`cueq_plans`、`handle_mode: "stable"`、`versions`）；`--eval-pos` 参照改用适配器的 `reference_adapter()` 在 CPU 上计算。不给该参数时走原代码路径。
- `molink/jaxmlp/cueq.py`（新）：plan 记录器（先复制参数再调用原函数）、库路径、`cueq_plans.txt` 写出、custom_call 解析。
- `molink/jaxmlp/force.py`：`read_meta` 接受 `/1`、`/2`。
- `sdk/examples/jax_probe/cueq_loader.h`（新，由实验版转正并修正上述 3 处）、`pjrt_util.h`（可选查找 Gpu_Custom_Call 扩展）、`jaxc.cpp`（可选第 5 个参数 `cueq_plans.txt`）。
- `sdk/modules/jax_mlp/jax_mlp_module.cpp`：`/2` 时在 `DeserializeAndLoad` 前装库、回放 plan、注册；`handle_mode` 只接受 `stable`。
- `tests/test_jaxmlp_cueq.py`（新）：custom_call 解析与 plan 文本格式。

### 结果

**B2-2 回归**（`b2_2_regress/`）：改动前后各导出一次 pair_mlp（openmm_dev，C=46665）和 DPA4 压实版（openmm_dpa4c，C=46665/C2=15837）。`model.mlir`、`compile_options.pb` 逐字节相同，`meta.json` 内容相同。

**cueq 导出**（`b2_5/export.sh`，openmm_dev_cueq，`JAX_PLATFORMS=cuda,cpu`）：耗时 50 s；2 个 plan，handle 为 [0, 1]；StableHLO 含 2 个 `uniform_1d_cuda`，没有其他 custom_call。CPU naive32 参照的 md 构型能量为 3.338044，与 B1 一致。正式 `jaxc` 生成 99235 bytes 的 `.pjrt`（sm_75，PJRT 0.114），耗时 4 s。

**OpenMM 端到端**（`b2_5/run_final.sh` → `run_final/`；openmm_dev、shim 开、mixed、PJRT 插件为 openmm_dev_cueq 的 `xla_cuda_plugin.so`）：

| 帧 | 对数 | 能量误差（基线） | 力误差（基线） | 判定 |
|---|---:|---|---|---|
| cubic ×3 Context | 7113 | 2.534e-7（4.918e-7） | 1.578e-7（1.158e-7） | 通过 |
| md ×3 Context | 7263 | 2.057e-7（2.057e-7） | 1.274e-7（1.135e-7） | 通过 |
| 闭环 100–500 步 | 7119–7274 | ≤ 3.399e-7（≥ 1.548e-7） | ≤ 1.455e-7（≥ 1.077e-7） | 5 帧全部通过 |

- 判据同 B1：误差 ≤ 2·max(基线, 噪声)。基线为 naive32 − naive64；噪声为 3 个 Context 之间的极差（能量 0，力最大 2.98e-8）。
- 第一个 Context 创建耗时 2.40 s，其中 plan 回放 2.02 s；之后每次创建 0.04–0.05 s，回放 0 s。
- 闭环 1.451 ms/步（500 步，含 5 次读状态；只是冒烟时顺带记录，不是计时实验）。
- `'jax' in sys.modules` 为 False。
- 同一套流程在改报错文字之前的构建上也跑过一次（`run/`），7 帧全部通过。

**负对照**（`negative/result.json`，`pass: true`）：每种都在建 Context 时报错，并写明原因。
- `OPS_JAX` 路径错：`dlopen /nonexistent/libcue_ops_jax.so failed: ... No such file or directory`
- handle 改成 7：`cueq handle mismatch for plan 0 (b1_uniform_1d): exported 7, replayed 0 (<plans 路径>)`，并列出两种可能原因
- `handle_mode` 改成 `rewrite`：`meta handle_mode 'rewrite' not supported (only "stable")`

**运行期回归（`/1` 格式，新模块）**：
- pair_mlp：原样运行 `jaxmlp_base/pair_mlp_gpu.py` + `pair_mlp_ref.py`（openmm_dev 的 PJRT 插件），`failures: 0`。见 `pair_regress/`。
- DPA4：原样运行 `jaxmlp_base/compact_check.py`。压实版与不压实版两个构型都在 2 倍噪声之内；溢出负对照在第 2 次评估时报错；压实/不压实耗时 25.72 / 71.22 ms/步，比值 0.361（11 月 25 日在 180 上同样是 0.361）。`failures: 0`。见 `dpa4_regress/`。

**CPU 测试**：`pytest tests/test_jaxmlp_cueq.py tests/test_jaxmlp_export.py tests/test_forces_jax_mlp.py tests/test_jaxmlp_pair_mlp.py`，openmm_dev，24 passed。

### 仍未覆盖

- 多卡且宿主不在 0 号卡的情形（修复 #2）没有实测。（**仍未测**，用户："这个真的测不了"）
- 同一进程加载两个**不同**的 cueq 模型时，第二个会因 handle 错位报错，不会算错。要支持这种情况需要 H2（改写 handle 后在进程内编译），按设计稿须先征得用户同意。（**已补测并更正**：只有 batch 不同的模型共用 handle、不报错；plan 结构不同时才报错。见下节"补测"1。）
- OpenMM 进程里，cue 库用的是 OpenMM 已加载的 nvrtc/cublas（openmm_dev），而不是导出环境 pip 装的那一份。本探针结果正确，但两边的版本差异没有逐项核对。（**已补测**：版本 12.9.2 对 12.9.3，结果一致。见下节"补测"2–3。）
- B3（nsys 确认 kernel、整模、计时）没做；整模需要用户指定自有模型。（**已做**，MACE-OFF24 medium，见 `../2026-12-04_mace_fulda/RESULTS.md`。）

## 补测：两个不同模型同进程、CUDA 库来源、能量噪声（2026-12-03 晚，kasuga01 2080 Ti）

用户 2026-12-03："好消息 （我也没测过多卡。。。。 (抱歉 这个真的测不了   然后剩下的可以测一测"。多卡不测，其余未覆盖项都补测了。脚本 `b2_5/run_remaining.sh`、`cueq_two_models.py`、`cueq_energy_spread.py`。

### 1. 同一进程加载两个不同的 cueq 模型

- **只有 C2 不同（15837 与 16000），plan 去重后相同**：两个 plan 只有 `batch_sizes` 不同，B 回放直接拿到 A 的 handle 0/1，耗时 0 s，加载成功，能量与 A 逐位相同（`two_models/`）。说明 cue 去重时不看 batch 大小。上节"仍未覆盖"里"不同模型一定会错位"的说法不准确，应改为：**plan 结构不同**的两个模型才会错位。
- **plan 结构不同（FP32 与 FP64，math_dtype 为 0 与 1）**（`two_models_f64/`）：
  - 先建 A（FP32）的 Context，正常。
  - 再建 B（FP64）：plan 0 回放得到 handle 2（导出时为 0），create 报错：`cueq handle mismatch for plan 0 (b1_uniform_1d): exported 0, replayed 2 (model_f64/cueq_plans.txt) ...`
  - 之后 A 的 Context 再算一次，能量逐位相同，力最大差 2.98e-8（在力噪声内）；在同一进程里再新建一个 A 的 Context，能量逐位相同。
  - B 在新进程里单独加载正常，能量 3.2173926980，FP64 参照为 3.21739270。
  - 结论：会被核对拦下，并报出原因；已经在跑的模型不受影响。要支持这种情况得走 H2。

### 2. cue 库用哪一份 nvrtc/cublas（`libs/versions.txt`）

| 来源 | nvrtc | cublasLt | cublas |
|---|---|---|---|
| openmm_dev（`targets/x86_64-linux/lib`，OpenMM 进程里默认被复用的那一份） | 12.9 | 120902 | 12.9.2 |
| openmm_dev_cueq 的 pip wheel（导出时的那一份） | 12.9 | 120903 | 12.9.3 |

用 `LD_PRELOAD` 先装入 pip 的三个库，OpenMM 和 cue 就都用 pip 那一份（日志里 7 次 `reuse .../site-packages/nvidia/...`）。照原流程跑单点、闭环和参照（`run_piplibs/`）：力 7 帧全部通过；能量 6 帧通过，loop500 误差 3.933e-7，超过原判据上限 3.096e-7（2×基线 1.548e-7，噪声估计为 0）。

### 3. 能量噪声（`spread/`）

在 loop100 / loop500 的坐标上，两组库各建 5 个 Context，每个求 20 次能量：

| 坐标 | openmm_dev 库 | pip 库 | 极差 |
|---|---|---|---|
| loop100 | 3 个取值，计数 14/78/8 | 同样 3 个取值，计数 19/75/6 | 4.768e-7（2 个 FP32 ulp） |
| loop500 | 3.3811709881 ×4，3.3811712265 ×96 | ×1，×99 | 2.384e-7（1 个 ulp） |

- pip 组 loop500 得到的 3.3811709881，在 openmm_dev 库那组的 100 次里也出现了 4 次。**所以这次超限是能量本身的运行间抖动，与用哪份库无关**。
- 前面"3 个 Context 估出能量噪声为 0"是低估，实际有 1–2 个 FP32 ulp；B2-5 节结果表里的"能量噪声 0"按此更正。
- `cueq_ref.py` 新增可选参数，读入实测极差：能量噪声取 max(3 Context 极差, 实测极差 4.768e-7)，判据公式不变。用它重新判定：`run_piplibs` 与 `run_final` 两组 7 帧全部通过（`result_spread.json`、`ref_spread.txt`），两组误差基本一致（loop500 分别为 3.933e-7 / 1.548e-7，正好差 1 个 ulp）。原先噪声取 0 的判定结果保留在 `result.json`。

### 仍未覆盖

- 多卡（用户说测不了）。
- B3（nsys、整模、计时）。（**已做**，见 `../2026-12-03_mace_jax/RESULTS.md`、`../2026-12-04_mace_fulda/RESULTS.md`。）

**判据更正**：用户 2026-12-03 对上面能量超限的评语："设置的 上线太小了"。能量噪声原来取 3 个 Context 的极差（0），比 FP32 能量的实测抖动（1–2 个 ulp，极差 4.768e-7）还紧。之后 `b2_5/run.sh`、`run_final.sh`、`run_remaining.sh` 调用 `cueq_ref.py` 时都带上 `spread/*.json`，能量噪声取实测极差。B1 和 B2-4 的能量判据也是用"5 次重复噪声为 0"，当时能通过，只是因为 cueq32 与 naive32 的能量恰好逐位相同；今后沿用这些判据时，能量噪声都按实测的 FP32 抖动取。
