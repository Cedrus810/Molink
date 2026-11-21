# JAX MLP 第 1 步：PJRT 可行性实验（2026-11-19，181）

依据：`docs/JAX_MLP_DESIGN.md` §3.3（四个问题）、§4 第 1 步。用户 2026-11-19 对"要我按设计稿 §4 第 1 步，先在 181 上做 PJRT 可行性实验吗？"答"可以"。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| 本文 §1、§2 | 四个问题的结论与证据 |
| `docs/JAX_MLP_DESIGN.md` §3.3、§6 | 结论对应的决策表、待用户决定的第 3 条（primary-context shim 能否上生产） |

## 0. 做了什么

| 部分 | 文件 | 说明 |
|---|---|---|
| 构建期 | `export_harmonic.py` | JAX（CPU）把谐和对势的 能量 + 力（`jax.value_and_grad`）导出为 StableHLO 文本 `artifacts/harmonic.mlir`；另导出带 donation 的 `harmonic_alias.mlir`（Q4）；序列化 CompileOptions；写确定性输入与 CPU float32 / float64 参考 |
| 运行期 | `pjrt_probe.cpp` | 不 import jax：`dlopen` `jax_plugins/xla_cuda12/xla_cuda_plugin.so` → `GetPjrtApi` → 建 client → 编译 → 执行；只用 PJRT C API + CUDA driver API |
| 头文件 | `third_party/xla/pjrt/c/` | `pjrt_c_api.h`、`pjrt_c_api_stream_extension.h`、`pjrt_c_api_gpu_extension.h`，取自 OpenXLA 提交 `dcf304bc5dca1932b99f740b911dbd73631a1a69`（jax v0.11.1 的 `third_party/xla/revision.bzl` 所钉）；头文件 API 0.114 = 插件实测 0.114 |

体系：64 原子链、63 个键，k = 1000 kJ/mol/nm²，r0 = 0.15 nm（导出时定死形状）。

**与设计稿不同**：设计稿写"OpenMM CUDA context 为当前时"。本实验没有起 OpenMM，而是用 `cuCtxCreate` 自建一个 context 当"宿主 context"（`created` 模式），因为 OpenMM CUDA 平台就是这样建 context 的（`MERGE_KOKKOS_PLAN.md` §1.1 P0-3：OpenMM 用 `cuCtxCreate_v2`）；另跑 `primary` 模式（宿主 = 设备 primary context，相当于用了 primary-context shim 的 OpenMM）。真 OpenMM context 留到第 2 步 `abi.module` 里验。

复现（181，`openmm_dev` 只读使用，没装任何包）：

```bash
cd experiments/2026-11-19_jax_pjrt_feasibility
JAX_PLATFORMS=cpu /home/ruigengji/miniforge3/envs/openmm_dev/bin/python export_harmonic.py --out artifacts
g++ -std=c++17 -O2 -g -I third_party -I /home/ruigengji/miniforge3/envs/openmm_dev/targets/x86_64-linux/include \
    pjrt_probe.cpp -o pjrt_probe -lcuda -ldl -lpthread
SP=/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages
./pjrt_probe $SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so artifacts primary 2000 bfc   # created|primary × platform|bfc|cuda_async
```

环境：RTX 2080 Ti，驱动 580.196.07（CUDA 13.0），插件自带 runtime 12.9、cuDNN 9.24；导出脚本实际 import 到的是 jax 0.10.2（`openmm_dev` 里两套 dist-info），0.11.1 插件编译它的 StableHLO 文本没有问题。
运行前 181 负载：load 0.4，GPU 0 %、显存 1 MiB、无计算进程（每次跑前单独查）。

## 1. 结论

| 问题（§3.3） | 答 | 证据（日志） |
|---|---|---|
| Q1 PJRT 用哪个 context | **设备 primary context**；而且建 client（以及 compile / execute）后把调用线程的当前 context 换成 primary，**不换回来** | `run_created_*.log`：`ext-ready stream ctx=primary`；`[ctx] current after client create: primary`（宿主是 created context） |
| Q2 外部设备指针当输入（不拷贝） | **能**：`PJRT_Client_CreateViewOfDeviceBuffer` 包住宿主 context 里 `cuMemAlloc` 的内存，跨 context（created 模式）也读得对 | 所有 6 个日志 `[Q2/Q3 …] MATCH max|dF|=1.72e-05 |dE|=0` |
| Q3 与宿主 stream 排序、不同步 host | **primary 模式能**，**created 模式不行**（见下表） | 见下 |
| Q4 输出写进宿主缓冲 | **能**：把包住宿主 `d_forces` 的 view 作为 donated 输入（`tf.aliasing_output = 0`），输出指针就是宿主指针，内容正确；两种模式都成立 | `[Q4] output ptr == host d_forces …max|dF|=1.72e-05` |

Q3 的做法（唯一可行的一种）：宿主 stream 上 `cuEventRecord` → `cuStreamWaitEvent(PJRT 外部就绪 stream, event)`（stream 由 Stream 扩展 `get_stream` 给出）→ `CreateViewOfDeviceBuffer(stream = 该 stream)`；输出侧用 Stream 扩展 `wait_stream(宿主 stream, 输出 buffer)`。
测法：另一条宿主 stream 上先 sleep 300 ms 再把真坐标拷进去；两个负对照（去掉输入排序 / 去掉输出排序）应当读到错数据。

| 模式 × 分配器 | 正例 | 负对照：无输入排序 | 负对照：无输出排序 | host 被卡 300 ms 的位置 | 每步墙钟（2000 步，8 步窗口） |
|---|---|---|---|---|---|
| primary × **bfc** | MATCH | MISMATCH | MISMATCH | **无**（300 ms 出现在宿主 stream 同步里，即 GPU 侧等待） | **72.9 µs**（只有宿主工作的底线 5.1 µs） |
| primary × cuda_async | MATCH | MISMATCH | MISMATCH | 无（execute 约 1 ms） | 79.4 µs（底线 5.7） |
| primary × platform | MATCH | MISMATCH | MATCH（负对照失效） | execute 里 | 692.6 µs（底线 5.3） |
| created × bfc | MATCH | MISMATCH | MISMATCH | **CreateView 里** | 2399.6 µs（底线 5.5） |
| created × cuda_async | MATCH | MISMATCH | MISMATCH | CreateView 里 | 2399.5 µs（底线 5.4） |
| created × platform | MATCH | MISMATCH | MATCH（负对照失效） | CreateView / execute 里 | 690.0 µs（底线 5.6） |

- primary × bfc：两个方向都由 GPU 侧排序，host 不等，两个负对照都能区分对错。**按设计稿 §3.3 的决策表，这是"只能用 primary context"一档**：要么宿主也用 primary context（primary-context shim，用户待定 §6 第 3 条），要么接受 created 模式的代价。
- created 模式：结果对，但 host 在 `CreateViewOfDeviceBuffer(stream=…)` 里被卡到输入就绪为止（三种分配器都这样），每步 2.4 ms（bfc / cuda_async）。为什么只在 created 模式卡住，**不知道**（没读 XLA 源码，没用 nsys）。
- `platform` 分配器（"synchronous passthrough"）在 primary 模式下也让 execute 卡住；不用它。
- 不带排序的 `view(stream=null)` + 只让外部就绪 stream 等 event（`in=event->ext, view(stream=null)`）：MISMATCH，说明外部就绪 stream 不是执行 stream，排序必须通过 view 的 `stream` 参数传进去。
- `CreateViewOfDeviceBuffer(stream=宿主自己的 stream)` 直接报错：`GetStreamFromExternalStream failed to find stream. Only GPU streams used for dlpack imports are supported.`
- 正确性：GPU 结果与 CPU float32 参考 max|ΔF| = 1.72e-5（|F| 最大 293），|ΔE| = 0；CPU float32 与 float64 之间是 1.45e-5，同一量级（float32 舍入）。

## 2. 坑

- `CreateViewOfDeviceBuffer` 的 `on_delete_callback` 头文件写"可为 nullptr"，实测传 nullptr 时第一轮 view 销毁后进程 `std::bad_function_call` 崩溃（`crash_before_on_delete_fix.log`，以及第二次运行崩在同一轮之后）；改传空操作回调后 6 次运行都没再崩。没做反向复现（改回 nullptr 再跑一次）。
- PJRT 调用后线程的当前 context 被换成 primary：在 `abi.module` 里必须先 `cuCtxGetCurrent` 存下，PJRT 调用后 `cuCtxSetCurrent` 恢复。
- 不能用默认分配器配置：默认 BFC 会预占约 75 % 显存；本实验一律 `preallocate=false`。

## 3. 每步 72.9 µs 是什么

量：2000 步循环的墙钟 / 步；每步 = 宿主 stream 上一次 memset + 3 个 view + execute + 2 次 `wait_stream` + 一次 D2D 拷贝 + 回收 8 步前的 PJRT buffer；host 不等 GPU，只在 8 步窗口处等旧 event。
对照：同一循环去掉 PJRT（只有宿主工作）5.1 µs。差 ≈ 68 µs/步，是 64 原子小函数上 PJRT 的固定开销。
参考值（不同机器，只看量级）：PythonForce + JAX +3.1–5.2 ms/步（2080 Ti，`MERGE_KOKKOS_PLAN.md` §1.1）；`abi.module` φ/ψ +0.0034 ms（5090，`experiments/2026-11-04_fulda_5090/RESULTS.md`）。
这 68 µs 里 host 调度和 GPU 执行各占多少没有拆（没用 nsys）。

## 未确认（Claude 推断）

- created 模式 CreateView 卡 host 的原因：猜是 XLA 对跨 context 的外部 stream 退化成同步，未查证。
- 用 Q4 的 aliasing 后可以省掉每步那次 D2D 拷贝和 forces 输出的分配，开销可能再降；未测。
- `abi.h` 的 `forces` 是累加还是覆盖、真 OpenMM context 下表现是否与 `cuCtxCreate` 模拟一致：留第 2 步核对。
