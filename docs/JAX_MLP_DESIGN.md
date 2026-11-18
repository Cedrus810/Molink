# JAX MLP 同一步出力（`force_provider` + `same_step`）接入 MOLINK（设计草稿）

> **状态：Claude 起草（2026-11-11），待用户审。** 只写了文档，没有写代码、没有跑实验。
> 方向依据：ARCH §7（"Build 重，Run 轻"）、`docs/MERGE_KOKKOS_PLAN.md` §4 第 4 条（JAX MLP 不走 PythonForce，改为编译后在进程内执行）。
> §6 列了几件只有用户能给的信息（JAX MLP 在哪、谁在写 JAX 接口），定下来之前第 1 步之后的实施不动。

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §1.1、§7、§13 | 运行时不要求框架在进程内；去框架化的术语（No Python / No framework runtime）；不先写没依据的抽象层 |
| `docs/ABI_MODULE_LOADER_DESIGN.md` 全文 | 本设计让 JAX MLP 变成一个普通的 `abi.module` 模块，用已有的标准缓冲区表 |
| `docs/NEIGHBOR_LIST_DESIGN.md` §2.3 | MLP 需要邻居；`neighbor_pairs` 已经有了 |
| `docs/MERGE_KOKKOS_PLAN.md` §1.2、§4 | 两个 CUDA context 之间的切换成本（P0-3：每次力评估约 216 µs）与 primary-context shim |
| `docs/CONTRACT_v0.2.md` §3.7、§4.4 | `adapter` 字段；JAX MLP 例子原先假设走 PythonForce（已被实测否定） |
| `experiments/2026-10-27_startup_breakdown/RESULTS.md` | 冷启动分段：`import jax` 冷 20 s、热 0.6 s |

## 0. 用户原话

- 2026-10-27（谈 JAX）："问题是 现在jax 在写着呢 所以 这个runtime 就这么重要 （其实jax 好处就是轻一些 不是一个巨大 库炸nfs"；"是 这样的 他们的jax 接口 不是给jAXPBSA用的 是给MLP用的所以 我俩不是一套runtime了"
- 2026-10-27："JAXPBSA、openmm-ES、JAX MLP  都要动的 因为都是我开发的。。。"
- 2026-10-27（谈 JAX MLP）："这是未来 计划（慢慢来  所以要通用 runtime"
- 2026-11-08（openmm-ES 窗口记录，见 `openmm-ES/docs/design_molink_leg.md:23`）："gyrate 做  hydration（水合数） 做   ML-CV → 等对面写完 jax 推理接口 怕不是 叫 对面接jax （写为远期目标）"
- 2026-11-11（对"往通用 runtime 走缺的大功能……JAX MLP 同一步出力的通路连设计都还没有"）："是的  准备  这些 然后 准备 jax 哪些玩意儿 我们是不是可以 给他   写设计草稿了"

## 1. 事实

| 事实 | 出处 |
|---|---|
| PythonForce 跑 JAX（GPU、jit、自动微分）每步额外 3.1–5.2 ms，water_9nm 上偶发 NaN（OpenMM PythonForce 工作线程路径） | `docs/MERGE_KOKKOS_PLAN.md:37`（openmm_kokkos P1-4，2080 Ti） |
| 两个 CUDA context 之间每次力评估 GPU 空等约 216 µs；primary-context shim 能降到 +0–2 µs，但会让同卡所有 OpenMM / Torch / JAX 共用一个 context | `docs/MERGE_KOKKOS_PLAN.md:36` |
| MOLINK 现有 `abi.module` 已在 OpenMM 自己的 context、自己的 stream 上执行 C ABI 模块，每步开销 µs 级（5090 φ/ψ +0.0034 ms） | `experiments/2026-11-04_fulda_5090/RESULTS.md` |
| `openmm_dev` 里装了 `jax_cuda12_pjrt` 0.11.1；插件 `jax_plugins/xla_cuda12/xla_cuda_plugin.so` 导出 `GetPjrtApi`（PJRT C API 的入口） | 本窗口 `ls` / `nm -D`（2026-11-11） |
| `jaxlib/include` 只带了 `xla/ffi` 的头文件，没有 `pjrt_c_api.h` | 同上 |
| `import jax` 冷启动 20 s、热 0.6 s（181，CPU） | `experiments/2026-10-27_startup_breakdown/RESULTS.md` |
| openmm-ES 把 ML-CV 列为"等 MOLINK 写完 JAX 推理接口"的远期目标 | `openmm-ES/docs/design_molink_leg.md:129`（对方文档，未核实其进度） |

## 2. 候选做法

| | 做法 | 热路径里有什么 | 主要问题 |
|---|---|---|---|
| A | OpenMM `PythonForce` 回调 JAX | Python + JAX 调度 | 实测每步 +3–5 ms、偶发 NaN（§1）。**不做** |
| B | MD 进程里起 Python，用 dlpack 把 OpenMM 的缓冲交给 jit 过的 JAX 函数 | Python + JAX 调度 | 每步仍过 Python；MD 进程要 `import jax`（冷 20 s，用户的痛点）。不推荐 |
| **C** | **构建期**用 JAX 把"能量 + 力"导出、编译成 XLA 可执行文件；**运行期**一个普通的 C ABI 模块（`abi.module`）用 PJRT C API 装载并执行它 | 只有 PJRT 执行，无 Python | context / stream 怎么对上 OpenMM（§3.3）；静态形状（§3.4）；PJRT 头文件要自带 |
| D | 把 MLP 手写成 CUDA kernel | 无 | 每个模型重写一遍；ARCH 的 Compilable 档，长期目标，不是这次 |

**建议 C。** 理由：
- 符合 ARCH §1.1"编译期可以用 JAX，运行期不要求它在进程内"；MD 进程不 `import jax`，只 `dlopen` 一个 PJRT 插件（对着用户"openmm 带一个torch 加载能慢到爆炸"的痛点）。
- 对 MOLINK 来说 JAX MLP 就是又一个 `abi.module` 模块：`positions` / `box` / `neighbor_pairs` 进，`forces` / `energy` 出，runtime 和 `abi.h` 都不用改。openmm-ES 的 ML-CV 以后也能走同一条路（CV 的梯度同样由导出的函数给出）。

## 3. 做法 C 的设计

### 3.1 构建期（Python，有 JAX）

```text
JAX 模型 + 参数
  -> E(R, box, pairs)；F = -∂E/∂R 用 jax.grad 在构建期一起导出（ARCH §5 末："力的反向必须进编译图"）
  -> jax.export 得到 StableHLO
  -> 交给 PJRT 插件编译成可执行文件，序列化成文件（与 GPU 架构、插件版本绑定）
  -> 产物：<model>.pjrt（可执行文件）+ <model>.weights（参数）+ manifest（输入输出形状、dtype、单位、需要哪些标准缓冲区）
```

- 参数作为输入缓冲，而不是常量烤进图里：换参数不用重编。
- 单位在构建期换好（nm、kJ/mol），运行期不再换。
- 可执行文件的身份：插件版本 + GPU 架构 + 导出时的形状，写进 manifest；不用 hash（契约 v0.2 §2、全局规则）。

### 3.2 运行期模块（C++，`abi.module`）

- `create`：`dlopen` PJRT 插件，`GetPjrtApi()`；建 client；读可执行文件与参数，上传参数一次（模型权重一次加载、长驻显存，ARCH §7.3）。
- `enqueue`：把本次的 `positions`（device float32）、`box`、`neighbor_pairs` / `neighbor_counts` 作为 PJRT 输入，执行；输出力写进 `forces`、能量写进 `energy`。
- 不调 `cudaSetDevice`、不同步 host，只在 runtime 给的 stream 上排工作（`ABI_MODULE_LOADER_DESIGN.md` §2.7）——**这一条 PJRT 能不能做到，正是 §3.3 要先回答的**。

### 3.3 最大的未知：PJRT 能不能在 OpenMM 的 context / stream 上干活

| 问题 | 为什么要紧 | 怎么回答 |
|---|---|---|
| PJRT CUDA 插件用哪个 CUDA context | 如果它自建或用 primary context，就和 OpenMM 是两个 context，每步付切换代价（§1：约 216 µs，相当于 5090 上 DHFR 一整步多） | 第 1 步实验：在 OpenMM context 为当前时建 client，查它实际用的 context |
| 能否把外部设备指针当输入（不拷贝） | 每步拷 3N 个 float 是小开销，但要知道 | 查 PJRT C API 是否有"由外部设备内存建缓冲"的接口，试 |
| 能否在指定 stream 上执行，或至少用 event 与 OpenMM stream 排序 | 不同步 host 是硬要求 | 同上 |
| 输出能否写进模块给的缓冲 | 否则多一次设备内拷贝（小） | 同上 |

可能的结果与对策：
- 能共用 OpenMM 的 context 并用 event 排序 → 直接按 §3.2 做。
- 只能用 primary context → 两条路：event 桥接（像 Kokkos 变体，每步付切换代价），或 primary-context shim（已有，`projects/openmm-kokkos` 的 `LD_PRELOAD`，但影响同卡所有 Context，需要用户决定能否用于生产）。
- 都不行 → 退回做法 B 作为过渡，或推迟。

### 3.4 静态形状与邻居

- XLA 要静态形状。MLP 的邻居表每步对数不同：按 `neighbor_pairs` 的容量（MOLINK 已经按容量分配、扩容时整次重算）编译成固定长度，多余位置用掩码；容量变了要用新形状重新编译，所以容量要按体系取得宽一些，扩容视为罕见事件（扩容时报错并提示重新导出，而不是运行中重编）。
- 原子数、元素类型在导出时定死；换体系就重新导出。
- 截断与平滑：MLP 自己的 cutoff 必须 ≤ 力场 cutoff，且在 cutoff 处平滑到 0（同邻居表设计 §2.1 的约定）。

### 3.5 精度

- `positions` / `forces` 是 float32（`abi.h` 现有约定，FP64 用户 2026-11-01 已决定不做）。MLP 内部精度由模型定。

## 4. 实施步骤与验收

| 步 | 做什么 | 验收 | 机器 |
|---|---|---|---|
| 1 | **可行性实验**（独立小程序，不进插件）：OpenMM CUDA context 为当前时建 PJRT client、装载一个 JAX 导出的小函数（例如谐和势），回答 §3.3 的四个问题 | 每个问题答"能 / 不能"，附证据；量一次执行的开销 | 181 冒烟 |
| 2 | 按第 1 步结果定路线，写 `sdk/examples/jax_probe/`：JAX 导出的谐和对势（用 `neighbor_pairs`），作为 `abi.module` 模块 | 与 `abi_probe` 的同一对势对照（能量、力），三精度 | 181 |
| 3 | 真实 MLP（用户的 JAX MLP，§6 第 1 条） | 与 JAX 在 Python 里直接算的能量 / 力对照；动力学稳定；与 TorchForce 版本（如有）同卡计时 | 先报计划表 |

## 5. 不做

- 运行中重新编译（形状变了就报错，提示重新导出）。
- 多 GPU、模型并行。
- 训练、在线学习。
- 把 JAX 编译器放进 MD 进程。

## 6. 待用户决定 / 提供

1. **JAX MLP 是哪个项目、在哪个目录、谁在写**（2026-10-27 用户说"他们的jax 接口……是给MLP用的"，路径与形态一直没给）。第 3 步要它。
2. 本设计的方向（做法 C、先做第 1 步可行性实验）可以吗？
3. 如果第 1 步发现只能用 primary context：能否把 primary-context shim 用在生产作业上（它会影响同卡所有 Context）。

## 未确认（Claude 推断）

- PJRT C API 能否接收外部设备指针、能否在指定 stream 上执行、CUDA 插件用哪个 context：都没查 PJRT 源码、没试。第 1 步就是回答它们。
- `pjrt_c_api.h` 要从 OpenXLA 公开源码按插件版本取一份放进项目（`third_party/`）；版本对不上会出错，没试。
- "MD 进程不 import jax 就能显著缩短启动"：PJRT 插件 `.so` 本身多大、冷读多久没量。
