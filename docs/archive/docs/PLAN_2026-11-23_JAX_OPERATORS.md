# 横向扩大：JAX 作为 MLP 底座 施工计划（2026-11-23，host-a 窗口 molink-ea）

> **2026-12-07 状态（整理文档时补）**：✅ 已按 `docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md` 全部施工完成；下面"挂起 / 没有写任何代码"已过时。

> **2026-11-24 挂起**：用户"然后 你那面计划  往后挂着 先解决 openmm-es的问题"（先做 MOLINKForce 与 OpenMM 力计算并行）。
> **状态：Claude 起草（2026-11-23）。用户对方向答"可以  你先写计划 。。。"；逐步施工计划见 `docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md`（待用户审）。没有写任何代码。**
> 第一版（同日）按"JAX 写的 CV / 偏置"写；用户随后说 JAX 主要给 MLP 做底座、不用管 openmm-ES 那边，本版按此重写。
> 上位设计：`docs/JAX_MLP_DESIGN.md` 全文（做法 C：构建期 JAX 导出，运行期 PJRT 执行，MD 进程不 import jax；§4 第 1–3 步结果）；
> `docs/MULTI_MODULE_FORCE_DESIGN.md`（M-B：一个 MOLINKForce 挂多个模块、共享邻居表）；`docs/NEIGHBOR_LIST_DESIGN.md` §2.3；ARCH §1.1、§7。

## 0. 用户原话

- 2026-11-23："好了 我们准备 继续 横向扩大补jax 行不行"；对"A 恢复 JAX MLP / DPA4 线，还是 B 让 KERNELCRAFT / MOLINK 能接 JAX 写的 CV 或算子"答"B 是的    这个先写一个 计划"
- 2026-11-23："然后我们  jax  的 主要是 给 mlp 做底座 的  不用管那面  （嗯"
- 2026-11-24："jax 底座  类似像 openmm-torch 那个玩意儿 你理解了吧"；"这是真的嫌弃 openmm-torch"；"对的 而且 jax 在ml 情况下 也要比torch 快 啊"；（8.5.2 / 8.6.1 比对后）"那么问题 不大"
  → 目标定为 openmm-torch 的替代品（基本入口 `E(positions, box, globals)`、全局参数、`JaxForce` 构造器、两个 OpenMM 版本各编一份插件），细节见逐步施工计划。
- 2026-10-27："这是未来 计划（慢慢来  所以要通用 runtime"；"问题是 我们一大问题叫做 openmm 带一个torch  加载能慢到爆炸"
- 2026-11-19："第 2 步采用 primary-context shim；生产使用以真 OpenMM 验收通过为条件。"
- 2026-11-19（对"JAX 路慢 5 倍"）："不对啊 我们编译 jax 的时候 难道就没有核融合吗"

**我对"底座"的理解（与你说的可能不同）**：不是再接一个具体模型，而是让"任意一个用 JAX 写的 MLP"都能用同一套工具导出、同一个运行期模块加载、经 MOLINK 跑，
DPA4 是第一个用户。所以本计划和"恢复 DPA4 线"有重叠：DPA4 的未完成项（边压实、HLO 融合计数）收进来，作为底座的性能部分。不做 openmm-ES 的 ML-CV。

## 1. 现状（2026-11-23 读代码和文档核实）

| 已有 | 出处 |
|---|---|
| PJRT 在真 OpenMM 里执行 `.pjrt`（primary-context shim，2080 Ti / 5090 验收通过）；运行期只反序列化（4–11 ms），不编译、不 import jax | `sdk/examples/jax_probe/`、`docs/JAX_MLP_DESIGN.md` §4.3 |
| DPA4 的 JAX 版：导出脚本 + 运行期模块，接 `neighbor_pairs`；306 原子 NVE 正常 | `sdk/examples/jax_dpa4/`、`experiments/2026-11-19_dpa4_openmm/RESULTS.md` |
| 计时（306 原子）：5090 上 jax_dpa4 14.2 ms/步、DeepmdForce 5.0；2080 Ti 上 72.2 对 14.3 | `experiments/2026-11-19_dpa4_fulda/RESULTS.md`、`_dpa4_openmm/RESULTS.md` |
| DeepmdForce 经 MOLINK 的 `openmm_force` 适配器接入，`molink run` 能跑（这是"不走 JAX"的 MLP 接法） | `molink/forces/`、`experiments/2026-11-19_dpa4_molink_run/RESULTS.md` |
| 一个 MOLINKForce 挂多个模块、共享邻居表（M-B） | `docs/MULTI_MODULE_FORCE_DESIGN.md` |

| 缺口（底座要补的） | 出处 |
|---|---|
| 导出和运行期模块都是逐个模型手写的：`export_dpa4.py`、`jax_dpa4_module.cpp` 的输入输出布局写死 | 两个目录 |
| 边槽浪费：OpenMM 给的对表是含 padding 的超集，导出容量只能取全部原子对（93330 个槽里约 2.5 万有效） | `docs/archive/handoffs/HANDOFF_2026-11-19.md` §4、`docs/JAX_MLP_DESIGN.md` §4.5 |
| `--pair-capacity`（只给截断内原子对留位置）写了，没验证 | `docs/archive/handoffs/HANDOFF_2026-11-19.md` §3 |
| 慢在哪没拆：HLO 融合个数没数出来（11-20 开了头），没有 nsys 拆分 | `experiments/2026-11-20_dpa4_hlo_fusion/RESULTS.md` |
| `.pjrt` 与 GPU 架构绑定：5090 上是本机重编的；四个架构能否在一台机器上编齐没试过 | `docs/JAX_MLP_DESIGN.md` §4.3 |

## 2. 施工步骤

每步先冒烟再往下。对错验证在 180（2080 Ti）；构建在 181；host-b 只做计时，用前先问 openmm-ES、给你计划表。

| 步 | 做什么 | 验收 |
|---|---|---|
| **X1 统一接口** | 定一个"JAX MLP 模块"的约定：模型作者只写 `E(params, R, species, box, pair_i, pair_j, pair_mask)`（nm、kJ/mol），加参数 pytree；通用导出工具负责求力（`jax.grad`）、定静态形状、编 `.pjrt`、写 weights 和 manifest（原子数、元素、截断、边容量、GPU 架构、插件版本；身份不用 hash）。运行期一个通用模块按 manifest 接 `positions` / `box` / 邻居表，模型不同不用改 C++ | DPA4 改走通用工具后，和现在的 jax_dpa4 在同一卡上能量、力逐位相同（同一模型、同一形状，应当完全一样） |
| **X2 第二个模型** | 用一个小的 JAX 势（例如 JAX 写的对势 MLP）走同一套工具，证明"不改代码换模型" | 180：与该模型在 Python 里 JAX 直接算的能量 / 力对拍（单点 + 闭环），判据沿用 `docs/JAX_MLP_DESIGN.md` §4.3 已认可的那套 |
| **X3 边压实** | 模块里只把截断内的原子对按容量压进 `pair_i / pair_j`（截断外的不占槽）；超出容量就报错停下（用户 11-19 已同意"对数超过导出容量就报错停下"）。验证 `--pair-capacity` | DPA4：压实前后能量、力在 JAX 自身重复噪声内；计时比压实前少多少 |
| **X4 拆慢在哪** | 接着 11-20 的 HLO 融合计数（kLoop / kInput / kOutput / custom-call、有没有 cuBLAS），再在 181 上 nsys 拆一步的时间 | 一张表：每类 kernel 的个数和时间；回答"编译 jax 有没有核融合"和 5 倍差在哪 |
| **X5 接进 MOLINK** | 通用 JAX 模块进 `molink run` 的 force_provider（`openmm_force` 适配器的 builder 返回 MOLINKForce）；M-B 组合不在本计划内 | 180：DPA4 经 MOLINK 跑 + 续跑，与直接建逐位相同 |
| X6 | host-b 5090 计时（DPA4：通用 JAX 模块压实后 vs DeepmdForce） | 先给计划表，问过 openmm-ES、你说"跑"再跑 |

X1、X2 是"底座"本身；X3、X4 是性能；顺序做，X4 可以和 X2 并行（只读编译产物，不占 GPU 时间）。

## 3. 不做

- 运行期 import jax、PythonForce、dlpack 回调（`docs/JAX_MLP_DESIGN.md` §2 的 A / B）。
- openmm-ES 的 ML-CV / JAX 写的 CV（用户："不用管那面"）。
- 手写 MLP 的 CUDA kernel（设计稿做法 D）；X4 只拆不改。
- 不改 `abi.h`、MOLINKForce、生产环境（`openmm_dpa4c` 照旧只读用，导出在进程内绕开缺 flax 的三处）。

## 4. 风险

- **primary-context shim 影响同卡所有 Context**：已按你 11-19 的条件验收通过，不新增条件；shim 关时每步慢到毫秒级，不可用。
- **X1 的接口定窄了**：DPA4 之外的 MLP 可能要别的输入（例如电荷、长程项、三体角度表）。先只按"原子 + 元素 + 对表"定，manifest 留可选输入的位置；第二个真实模型来了再扩。
- **X3 未必够**：即使压实，JAX 路也没有 deepmd 的 Triton kernel；X4 拆完才知道差距主要在哪。
- **静态形状**：原子数、元素在导出时定死，换体系要重新导出。

## 5. 待用户决定

1. 本计划方向（X1–X6）行不行。
2. （X2 开工前）除了 DPA4，你打算往底座上放的 MLP 还有哪些？用来定 X1 接口要不要留别的输入。

## 未确认（Claude 推断）

- 压实能把 DPA4 的 JAX 路明显提速：按 93330 个边槽里约 2.5 万有效推的（约 3.7 倍浪费），没测。
- X1 改走通用工具后能与现在的 jax_dpa4 逐位相同：前提是导出的 HLO 一样；工具改了参数传入方式也可能让 XLA 的融合不同，到时以实测为准。
- `.pjrt` 能否在 181 上为别的架构编：不知道。
