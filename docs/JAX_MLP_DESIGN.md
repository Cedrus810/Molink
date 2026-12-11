# JAX MLP 同一步出力（`force_provider` + `same_step`）接入 MOLINK（设计草稿）

> **2026-12-07 状态（整理文档时补）**：下面的"待用户审 / 第 2 步未开工"已过时。第 1–3 步与 JAX 底座计划 7 项均已完成（`docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md`，`experiments/2026-11-25_jaxmlp_base/`、`2026-11-25_jaxmlp_fulda/`），后续路线 B 见 `docs/DESIGN_2026-12-03_CUEQ_ROUTE_B.md`。

> **状态：Claude 起草（2026-11-11），待用户审。** 2026-11-19 用户对"先在 181 上做 PJRT 可行性实验吗？"答"可以"，**第 1 步已做完**，结果见 §4.1 与 `experiments/2026-11-19_jax_pjrt_feasibility/RESULTS.md`；第 2 步未开工。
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

### 4.1 第 1 步结果（2026-11-19，181，2080 Ti；详见 `experiments/2026-11-19_jax_pjrt_feasibility/RESULTS.md`）

宿主 context 用 `cuCtxCreate` 模拟 OpenMM（created），另跑宿主 = primary context（相当于 shim 之后）；真 OpenMM context 留第 2 步。

| §3.3 问题 | 答 |
|---|---|
| PJRT 用哪个 context | 设备 primary context；调用后把线程当前 context 留在 primary（模块里要自己存 / 恢复） |
| 外部设备指针当输入 | 能（`CreateViewOfDeviceBuffer`，跨 context 也对） |
| 指定 stream / event 排序、不同步 host | primary 模式能（宿主 event → Stream 扩展 `get_stream` 给的 stream → view；输出用 `wait_stream`；两个负对照都能区分），每步 72.9 µs（底线 5.1 µs）；created 模式结果对但 host 在 CreateView 里被卡到输入就绪，每步 2.4 ms |
| 输出写进模块缓冲 | 能（donate 一个包住模块缓冲的 view，输出指针 = 模块指针） |

按 §3.3 决策表属"只能用 primary context"一档 → 走哪条路取决于 §6 第 3 条（primary-context shim 能否上生产），待用户决定。
分配器必须 `bfc`（或 `cuda_async`）+ `preallocate=false`；`platform` 分配器会让 execute 卡 host。

### 4.2 第 2 步计划（2026-11-19）

用户决定（2026-11-19，逐字）：
- "第 2 步采用 primary-context shim；生产使用以真 OpenMM 验收通过为条件。"
- "力缓冲语义已经能从现有装载器约定确定：模块覆盖写满自己的 forces，宿主负责累加进 OpenMM OpenMM 闭环与 executable 加载；跨 context 阻塞的源码追查、nsys 拆分可以后排"

已核对的装载器约定：`ABI_MODULE_LOADER_DESIGN.md` §2.3（`forces` float32[3N] 模块写满、runtime 不清零；`energy` **float64[1]** 覆盖）；`AbiToolSCuda.cpp` scatter 把它们按定点加进 OpenMM；enqueue 在 OpenMM 的 stream 上调用。插件不用改，JAX 模块是单独的 `.so`。

| 部分 | 内容 |
|---|---|
| 构建期 | `sdk/examples/jax_probe/`：JAX 导出 StableHLO（能量输出 float64[1]，`forces` / `energy` 两个输入 donate 给两个输出）→ 构建工具用 PJRT 在 GPU 上编译并 `PJRT_Executable_Serialize` 成 `.pjrt` 文件；键表与参数存 weights 文件 |
| 运行期模块 | create：dlopen PJRT 插件、建 client（bfc、不预占）、`PJRT_Executable_DeserializeAndLoad`（运行期不编译）、上传键表与参数一次；enqueue：OpenMM stream 上记 event → PJRT 外部就绪 stream 等它 → positions / forces / energy 建 view → execute（输出别名到 forces / energy）→ `wait_stream` 让 OpenMM stream 等输出；进出时存 / 恢复当前 context |
| 验收（真 OpenMM，`openmm_dev` 的 8.5.2.dev + 现有 `np-20261110T155946` 插件，181） | ① 单点：与同参数 `HarmonicBondForce` 比能量、力，三精度；② 闭环：带 JAX 模块跑动力学，定期把坐标拿到双精度 `HarmonicBondForce` 上复算比对，能量有限；③ 加载 `.pjrt` 而不是现编；④ shim 开 / 关各跑一次，记录模块看到的 context 与每步时间 |

**与设计稿不同**：设计稿第 2 步写"用 `neighbor_pairs` 的谐和对势"。这次用固定键表（随 weights 加载），不接邻居表。原因：用户把第 2 步的重点定为"OpenMM 闭环与 executable 加载"；邻居表留到下一步。

### 4.3 第 2 步结果（2026-11-19，181，2080 Ti，OpenMM 8.5.2；详见 `experiments/2026-11-19_jax_probe_openmm/RESULTS.md`）

- 代码：`sdk/examples/jax_probe/`（导出、`jaxc` 构建工具、模块、验收脚本）；插件没改。
- shim 开：单点 12/12（三精度 × N=64 / 3000，误差与 CUDA `HarmonicBondForce` 同量级）、闭环 Langevin 5000 步与 double 参照相对误差 ≤ 7.6e-7、平均键长等于平衡态 ⟨r⟩；每步比 `HarmonicBondForce` 多约 57 µs；运行期只反序列化 `.pjrt`（4–11 ms），不编译、不 import jax。判据由 Claude 拟定，用户 2026-11-19 认可（见下"验收"）。
- shim 关：结果也对，但每步 4.5 ms。
- 坑：OpenMM 给模块的 stream 是 legacy 默认 stream（句柄 0），不能直接交给 PJRT `wait_stream`（shim 关时闭环力错到 37%）；模块改为经宿主 context 里自建的 relay stream + event 中转。
- **验收（用户决定 2026-11-19）**：对"这套判据在 2080 Ti 和 5090 上都通过了，算不算你说的'真 OpenMM 验收通过'？"答"可以"。→ 第 2 步验收通过；按用户"生产使用以真 OpenMM 验收通过为条件"，jax_probe 这条路径（primary-context shim）满足生产使用条件。范围限于已测的：2080 Ti / 5090、OpenMM 8.5.2、玩具谐和键势、固定键表。
- fulda（RTX 5090，sm_120，2026-11-19，`experiments/2026-11-19_jax_probe_fulda/RESULTS.md`）：`.pjrt` 在本机重新编译；shim 开 / 关都是 15/15；shim 开每步比 `HarmonicBondForce` 多约 19 µs，shim 关 4.3 ms/步；PJRT client 首次创建约 2.8 s（之后 3 ms）。

### 4.4 第 3 步前置：DPA4-Mini 导出可行性（2026-11-19，181；`experiments/2026-11-19_dpa4_jax_export/RESULTS.md`）

用户原话（2026-11-19）："MLP/DPA4 他们吧。。。 DPA4 结构简单 同意吧。。。 结构 在 /home/ruigengji/OpenMMML-DPA4C"；"/home/ruigengji/OpenMMML-DPA4C 的 意思我把它整个推理逻辑 已经拆干净了  你 想要拼成 jax 推理版本还是 怎么搞 都可以"。→ §6 第 1 条（JAX MLP 是哪个）由此定为 DPA4。

- 路线（Claude 定）：deepmd 的 dpmodel（array-api）实现 + 图接口 `call_common_lower_graph`，按固定形状导出 StableHLO → `jaxc` → `.pjrt` → `abi.module`。
- 结果：导出成功，形状全固定，模型不产生 custom call（周期构型里我自己写的 `jnp.linalg.inv` 会引入 cusolver custom call，改为解析逆）；CPU 上与 deepmd 参照之差约为 rep 噪声的 1–3 倍（坐标 float64），坐标 float32 时力误差约 10 倍噪声；`jaxc` 在 2080 Ti 上编译 306 原子周期构型 10.6 s。未在 GPU 上执行。
- 为了不往生产环境装 flax，探针进程里绕过三处（RESULTS §2）。
- **与设计稿不同**：参数作为常量嵌在图里（§3.1 要求作为输入），换权重要重新导出。

### 4.5 第 3 步：DPA4-Mini 接 abi.module，真 OpenMM 冒烟（2026-11-19，183，2080 Ti；`experiments/2026-11-19_dpa4_openmm/RESULTS.md`）

用户 2026-11-19 对第 3 步计划答"安排 。。。。 dpa4  对照组 是有  dpa4 的环境 的 你知道十八"（同意计划，含"对数超过导出容量就报错停下"）。

- 代码：`sdk/examples/jax_dpa4/`（导出、模块、验收脚本）；接 `neighbor_pairs` / `neighbor_counts` / `box`；插件没改。
- 单点 6/6 PASS（phaseA 五个构型 mixed + cubic double；判据 Claude 拟定：GPU 与 deepmd 参照之差 ≤ 2 × max(同一导出 CPU float32 与参照之差, rep)）。周期构型力误差相对 max\|F\| 约 4e-6，来源是 float32 坐标。
- NVE 2 ps（dt 0.5 fs）：能量标准差 0.885 kJ/mol，phaseA DeepmdForce 0.905；无 NaN。
- 同卡计时（306 原子）：jax_dpa4 72.2 ms/步，DeepmdForce（`.pt2` 2 档）14.3 ms/步，慢约 5 倍。容量只能取全部原子对（OpenMM 给的对表是含 padding 的超集，小盒子里接近全部原子对），93330 个边槽里约 2.5 万有效；JAX 路径也没有 deepmd 的 Triton kernel。
- 溢出检查的报错路径没测；fulda 没跑（没有带邻居表的 sm_120 插件构建）。

### 4.6 直接接 OpenMMML-DPA4C 的 DeepmdForce；fulda（2026-11-19）

用户原话（2026-11-19）："你是要 撒谎 样子的mlp dap4  那种 ？"之后，对"JAX 路慢 5 倍"答"可以。。。   不对啊 我们编译 jax 的时候 难道就没有核融合吗"；"那么 就是直接给人家直接接molink 里面也是可以的"；对"直接接他们的插件还是先做完 JAX 边压实"答"先这么走。 openmm_dpa4c 就是 openmm_dev 克隆出来的分支"；"直接 fulda跑"。
→ Claude 理解为：先走"直接接他们的插件"（契约 `adapter.type: openmm_force`，DeepmdForce 原样进 System）；JAX 路的边压实暂停（`export_dpa4.py --pair-capacity`，写了，没导出没跑）。

- 共存（`experiments/2026-11-19_dpa4_molink_coexist/RESULTS.md`）：DeepmdForce 与 MOLINKForce 能在同一进程、同一 Context 里跑（181、fulda，shim 开 / 关）。DeepmdForce 在共存 Context 里与参照之差从约 2e-3 升到约 5.5e-2：**已查清**（用户"可以先查清楚"），与 MOLINK 无关——带 cutoff 的 NonbondedForce 让 OpenMM（mixed）持有的坐标相对输入舍入了约 1e-7 nm，DeepmdForce 在 OpenMM 读回的坐标上算与共存 Context 一致（2.3e-3，噪声 1.9e-3）；是单点对照的口径问题。
- fulda（`experiments/2026-11-19_dpa4_fulda/RESULTS.md`）：
  - **jax_dpa4 在 5090 上 TF32 出错（已修，根因确认）**：导出时 matmul 精度 DEFAULT，5090 上 XLA 走 TF32，单点 6/6 FAIL（cubic max\|dF\| 22）；只改为 `highest` 后 6/6 PASS。`export_dpa4.py` 默认改为 `highest`。2080 Ti 上的结果不受影响（无 TF32）。
  - sm_120 的 `.pt2` 要在 fulda 上重新冻结（228 s），且要设 `TRITON_PTXAS_BLACKWELL_PATH`（不激活环境时 Triton 找不到 Blackwell 用的 ptxas）。
  - 计时（306 原子）：DeepmdForce 5.0 ms/步，jax_dpa4 14.2 ms/步（shim 开；关 21.2），两者同一 Context 19.6。
- **MOLINK 接入层（2026-11-19，用户"可以"；`experiments/2026-11-19_dpa4_molink_adapter/RESULTS.md`）**：`molink/forces/`（通用 `openmm_force` 适配器 `attach`）+ `molink/forces/entries/dpa4_deepmd.py`（builder）+ `molink/forces/manifests/dpa4_deepmd.yaml`；测试 `tests/test_forces_openmm_force.py`。181 端到端：经 MOLINK 建的 DeepmdForce 与直接构建之差在重复噪声内，100 步末态一致。第一次运行发现 builder 从 System 推断周期性会错（attach 时 System 还没有 Force），已改为实例必填。
- **`molink run` 执行入口（2026-11-19，用户"下一步就补 molink run 的 force_provider + openmm_force 执行入口"；`experiments/2026-11-19_dpa4_molink_run/RESULTS.md`）**：`cli.py` `_run_force_provider`（driver 给 MD 侧、runtime attach + 建 Context + 分段推进 + checkpoint 续跑）；DPA4 经命令行在 181 跑 400 步、200 + 续 400 都通过；测试 `tests/test_run.py` 新增 4 个。

### 4.7 通用底座 任务 1（2026-11-25，`experiments/2026-11-25_jaxmlp_base/RESULTS.md`；计划 `docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md`）

用户 2026-11-24："jax 底座  类似像 openmm-torch 那个玩意儿"；2026-11-25："好了 然后你继续往下干吧"。
- `molink/jaxmlp/export.py`（通用导出：按边形式 / 基本形式、全局参数）+ `molink/jaxmlp/models/dpa4.py`；`sdk/modules/jax_mlp/`（通用运行期模块）。
- DPA4 改走通用工具：MLIR 与旧版逐字相同、CPU 参照逐位相同；GPU 上新旧差别在旧模块自身运行间噪声内（这条 JAX 路在 GPU 上本来就不逐位可复现）。
- 基本形式 + 全局参数（弹簧）与 HarmonicBondForce 一致，`setParameter` 后仍一致；架构不符 create 报错；没开 shim 打提示。
- 任务 2（2026-11-25）：第二个模型 `molink/jaxmlp/models/pair_mlp.py` 只写适配器、不改工具与模块，180 上单点与 500 步闭环对 float64 参照全部 PASS（RESULTS §3）。
- 任务 3（2026-11-25）：DPA4 边压实（C2 15837 对 46665 个边槽）结果在噪声内、溢出时报错停下；2080 Ti 306 原子 70.6 → 25.5 ms/步（RESULTS §4）。DeepmdForce 同类卡 14.3 ms/步（另一次测量）。
- 任务 4（2026-11-25）：编译后有融合——一次力评估约 335 个 fusion kernel + 160 次 cuBLASLt 矩阵乘，共约 500 次发射；时间分布因 180 无 nsys 没拆（RESULTS §5）。
- 任务 5（2026-11-25）：`molink.jaxmlp.force.JaxForce`（一行加进 System，同 TorchForce）与 `molink run` 的 builder / manifest `jax_mlp`；180 上经 `molink run` 跑 pair_mlp（续跑正常）与 DPA4（NVE 轨迹与 11-19 DeepmdForce 吻合到约 1e-3 kJ/mol）（RESULTS §6）。
- 任务 6（2026-11-25，fulda 5090，`experiments/2026-11-25_jaxmlp_fulda/RESULTS.md`）：同一协议下 JAX 不压实 14.34、压实 5.12、DeepmdForce 5.05 ms/步。
  nsys 拆分：JAX 每次评估是 1 个 CUDA graph、485 个 kernel，GPU 几乎不空闲，时间主要在 gemm fusion 和 scatter fusion；
  DeepmdForce 的 kernel 时间更少（4.62 对 5.07 ms），但主机要逐个发射约 750 次，GPU 约 13 % 在空等；建边表占 1.19 ms。
- 任务 7（2026-11-25）：插件对 OpenMM 8.6.1 编一份（源码不改），180 上 pair_mlp 结果正确、与 8.5.2 一致；shim 原只拦 `cuCtxCreate_v2`、8.6 用 `_v4`，已加 `_v4` 拦截，8.6 下每步 8.73 → 1.22 ms（RESULTS §7、§8）。

## 5. 不做

- 运行中重新编译（形状变了就报错，提示重新导出）。
- 多 GPU、模型并行。
- 训练、在线学习。
- 把 JAX 编译器放进 MD 进程。

## 6. 待用户决定 / 提供

1. ~~**JAX MLP 是哪个项目、在哪个目录、谁在写**~~ **已定（用户 2026-11-19）**：DPA4，"结构 在 /home/ruigengji/OpenMMML-DPA4C"，"怎么搞 都可以"（见 §4.4）。
2. 本设计的方向（做法 C、先做第 1 步可行性实验）可以吗？
3. ~~如果第 1 步发现只能用 primary context：能否把 primary-context shim 用在生产作业上（它会影响同卡所有 Context）。~~ **已定（用户 2026-11-19）**："第 2 步采用 primary-context shim；生产使用以真 OpenMM 验收通过为条件。"（见 §4.2）
4. 跨 context 阻塞的源码追查、nsys 拆分：用户 2026-11-19 "可以后排"。

## 未确认（Claude 推断）

- ~~PJRT C API 能否接收外部设备指针、能否在指定 stream 上执行、CUDA 插件用哪个 context~~：2026-11-19 第 1 步实验已回答，见 §4.1。
- ~~`pjrt_c_api.h` 要从 OpenXLA 公开源码按插件版本取一份~~：2026-11-19 已取（XLA `dcf304bc…`，API 0.114 = 插件 0.114），目前在实验目录 `third_party/`，未放进 `sdk/`。
- "MD 进程不 import jax 就能显著缩短启动"：PJRT 插件 `.so` 本身多大、冷读多久没量。
