# P4：多个 ML 模型共享一份边表（edge_builder + jax_mlp shared_edges）（2026-12-16）

用户 2026-12-16：“然后继续往下做 吧。。。”（接着 P3.1–P3.3）。设计：`docs/MODULE_DATAFLOW_DESIGN.md` §8。

## 1. 做了什么

- **`sdk/modules/edge_builder`（新，原生 CUDA 生产者，不给力）**：
  - 从这个 Force 共享的邻居表里挑出 r < rcut 的无序对，判定与 `molink.jaxmlp.export` 的 select() 相同（float32 坐标相减后转 double，最小镜像的公式同 inv3）；
  - 按候选对原来的顺序稳定压实，写进共享缓冲：`edges` int32[E·2]、`ecount` int32[2] = (边数, 溢出标记)；
  - 压实用的是 `cub::DeviceSelect::Flagged`（多 block）。
- **导出工具**（`molink/jaxmlp/export.py`）：新增 `--shared-edges`（需要 `--pair-capacity E`），形式为 `shared_edges`：
  - 输入换成 edges / ecount；
  - 能量函数沿用按边压实路径里那一份；
  - flag = max(flag_in, ecount[1])。
- **jax_mlp 模块**（`sdk/modules/jax_mlp/jax_mlp_module.cpp`）：
  - 认 `form = shared_edges`；
  - create 时从 `shared_buffers.inputs` 按 count 认出两块共享缓冲（2E 是边表，2 是边数），这种形式不要邻居表；
  - 每次 enqueue 把两块拷进模块自己的输入缓冲。
  - 构建在新目录 `build/jax_mlp-20261216df`，已登记的 `build/jax_mlp-20261216` 没有动。
- **构建**：`build/edge_builder-20261216`；插件用 P3.3 的 `df-20261216T142058`。

## 2. 验收（180，2080 Ti，CUDA mixed；pair_mlp，cubic 水 306 原子，周期，rcut 0.5 nm）

两份导出（`build_export.sh`）：X = 按边压实（C = 46665，C2 = 9000），Y = shared_edges（E = 9000）。
**CPU 参照**：同一组边下，两份导出的能量、力逐位相同（`cpu_ref_compare.txt`）。

`check.py`（`check_20261216T144928/check.txt`，ALL PASS）：

| 项 | cubic | md |
|---|---|---|
| X 对 CPU 参照（力，相对） | 2.0e-6 | 3.3e-7 |
| X2 对 X（两份独立转换邻居表，候选对顺序不同） | 1.8e-7 | 2.8e-7 |
| Y（edge_builder + 1 个模型）对 X | 2.3e-7 | 2.5e-7 |
| Y2（一份边表，2 个模型）对 2·X | 1.8e-7 | 2.1e-7 |
| Y2 开并发对 Y2 | 1.6e-7 | 1.4e-7 |

- 判据：相对力差 ≤ 2·max(X 对参照, X2 对 X)。依据是三角不等式：Y 与 X 各自偏离参照不超过 e，两者之差不超过 2e。能量另加下限 n_edges·ε64（double 求和换序的误差界）。
- 判据改过两次，都是我第一次写得太紧，FAIL 的原文分别保留在 `run_20261216T144606/check.txt`（单 block 版，同时测了第一版计时）和 `run_20261216T144835/check.txt`（多 block 版，同时测了现行计时）里：
  1. 第一版限值取 1 倍，md 上 Y 对 X 是 3.32e-7，恰好等于限值，被判 FAIL；
  2. md 上两种实测的能量差都恰好是 0，限值于是成了 0，而实测差 1.96e-16（一个末位），被判 FAIL。
- **重复求值不逐位相同**：X 和 Y 都是这样，原因是每次求值都重新转换邻居表、候选对顺序不固定（`docs/NEIGHBOR_LIST_DESIGN.md` §2.6），相对差在上面的限值内。这是邻居表本身的性质，不是共享边带来的。
- 跑 200 步动力学之后，Y 对 X 的力相对差 1.6e-7，能量相同到小数点后 6 位。
- 溢出：E = 5000 小于 7113 条边，第一次求值时 edge_builder 置溢出标记，jax_mlp 在下一次求值时报错（“neighbor pairs exceeded the exported capacity … 5000”）。
- 配置错误：edge_builder 没设 produces_forces = false 时，create 报错，提示用 setModuleProducesForces。
- 单元测试：`tests/test_jaxmlp_export.py::test_shared_edges_match_compact`（CPU 上逐位相同，溢出标记能传出来）；MOLINK 全量 309 passed（`tests_molink.txt`，加这个测试之前跑的）。

## 3. 冒烟计时（`bench.py`，每步 ms，1000 步 × 5 轮交替取中位数；只有被测的力，外加参数全 0 的 NonbondedForce）

| 配置 | 第一版 edge_builder（单 block 压实） | 多 block 压实（现行） |
|---|---|---|
| X1：一个按边压实模型 | 0.744 | 0.742 |
| Y1：edge_builder + 一个 shared 模型 | 1.147 | **0.574**（−23%） |
| X2：同一个 Force 挂两个按边压实模型 | 1.391 | 1.385 |
| Y2：edge_builder + 两个 shared 模型 | 1.605 | **0.997**（比 X2 快 28%） |
| Y2c：同 Y2，开并发 | 1.431 | **0.860**（比 X2 快 38%） |

- 第一版单 block 扫完 46,665 个候选对要约 0.4 ms，比让每个模型自己挑边还慢；改成多 block 之后，共享边才有收益。第一版的源码存在 `edge_builder_v1_single_block.cu`。
- 这个算例的 C = 46665 是全部原子对，没有真正利用 OpenMM 邻居表的截断；候选对越多，省下来的筛边计算越多。结论只代表这个体系和这张卡，正式数字要另做计划。

## 5. 复核后补的（P3.6–P3.10，2026-12-16）

复核（用户贴来，openmm-es 会话也转来同样三条）指出三个问题：
1. 共享边表没有语义一致性校验。复核者给的 CPU 反例：0.45 nm 的原子对，生产者 cutoff 0.4、模型 cutoff 0.5 时，能量为 0，而且没有任何错误标记。
2. `module_graph.py` 把 `addModule` 写在 `assert` 里，`PYTHONOPTIMIZE=1` 时模块不注册。
3. 入口不认 `concurrent_modules`（写了也被忽略），也没有邻居表声明和提交前检查登记。

已修：

- **P3.6 共享缓冲的语义契约**（`docs/MODULE_DATAFLOW_DESIGN.md` §9）：
  - 模块可选导出 `molink_module_buffer_contract(module, buffer)`，返回扁平 JSON：生产者报它写出的语义，消费者报它要求的语义。
  - 插件在全部模块 create 之后逐块比对，CUDA 后端和宿主中转都做：
    - 消费者要求的每个键，生产者必须给出、而且值相等（数按 1e-12 相对容差比，同 d_max 检查；字符串、布尔逐字比）；
    - 消费者声明了要求而生产者没有契约，也拒绝；
    - 消费者不声明要求时不比对。
  - edge_builder 给出：kind molink.edges/1、rcut_nm、periodic、n_atoms、atoms（all / group）、direction unordered_ij、order candidate、capacity。jax_mlp 的 shared_edges 要求其中除 order 以外的各项。dataflow_probe 也实现了，用来测这套机制本身。
  - 比对在插件里做，所以绕开 Python 入口、直接用 MOLINKForce 也拦得住。
- **P3.7 module_graph 入口补齐**（`molink/forces/entries/module_graph.py`）：
  - `addModule` 移出 assert，返回值不对时抛 ValueError；
  - 顶层和模块里不认识的键都报错（`concurrent_modules` 拼错时不会再被悄悄忽略）；
  - 新增 `concurrent_modules`、每个模块的 `neighbor_lists`（group_a "all" 或原子表、group_b、d_max、capacity）；
  - config 统一转成 JSON 对象。
- **P3.8 提交前检查**：模块库导出 `molink_jax_mlp_check_overflow_tag` / `molink_kc_check_device_error_tag` 时，入口自动给该模块的 config 补一个 tag，并按这个 tag 登记检查。
- **P3.9 XML**：
  - 共享缓冲、读写关系、produces_forces、concurrentModules 本来就在版本 3 的 XML 里；
  - 新发现并修了一处**不报错的配置损坏**：module_graph 生成的 config 以 `"}` 结尾，OpenMM 8.5.2 的 XML 读取会丢掉最后的 `}`，jax 模块按键查找、不要求 JSON 闭合，所以读回去照样运行。
  - `MOLINKForceProxy` 现在只在 config 以“转义字符 + 一个字符”结尾时，存成末尾多一个空格，读时去掉；其余 config 的 XML 逐字不变（4 个 C++ 回归仍与旧构建相同）。
- **构建**：插件 `df-20261216T152533`，jax_mlp `build/jax_mlp-20261216df`，edge_builder `build/edge_builder-20261216`（都已重编）。

验收（180；`contract_20261216T152857/contract_check.txt`，ALL PASS；`contract_check.py`）：

| # | 内容 | 结果 |
|---|---|---|
| P1 | 契约一致：edge_builder + 两个 shared 模型，`concurrent_modules: true`，经 module_graph 入口 | `getConcurrentModules()` 为 True；两个 jax 模块自动带 tag，检查按 tag 登记，`scopes_of(context)` 含这两个 tag；对 2·X 的力相对差 1.8e-7（限 3.9e-6）；好的一步提交前检查通过 |
| X1 | XML | 存、读、再存逐字相同；各模块 config 逐字相同；用读回的 System 建 Context，力与原来相差 1.4e-7 |
| N1 | 复核的反例：生产者 0.4 nm、模型 0.5 nm | 建 Context 时拒绝：“consumer module 1 requires rcut_nm = 0.5, producer module 0 gives 0.40000000000000002”；直接用 MOLINKForce 同样拒绝 |
| N2 | 生产者的邻居表只含 300 / 306 个原子 | 拒绝：“requires atoms = all, producer module 0 gives group” |
| N3 | 边表长度不同（生产者 E 9000，模型 E 5000） | 模型 create 拒绝（边表 count 不是 10000） |
| N4 | 生产者库没有契约（旧 dataflow_probe）；origin 标签不一致（CUDA、Reference 宿主中转） | 都拒绝；契约一致时正常运行 |
| E1 | 边溢出（E 5000，实际 7113 条边） | 走一步后，提交前检查在写输出之前报错（不用等下一次力评估） |

另外：
- `PYTHONOPTIMIZE=1` 下经入口建三模块的图：模块 3 个，顺序 [2, 0, 1]，concurrent True（180 实跑）；单元测试用 AST 确认 builder 里没有包着 addModule 的 assert。
- 回归：module_dataflow 的 D1–D6 共 66 项通过，4 个 C++ 测试与旧构建相同；module_graph 端到端通过（`../2026-12-16_module_dataflow/runs/20261216T152533/`）。
- MOLINK 全量 317 passed（`tests_molink_p36.txt`）。

复核指出、这次没做的：38% 里“换筛边实现的收益”和“跨模块共享的收益”还没拆开（单模型改用外部筛边就快了 23%）；候选对没换成按 cutoff 截过的邻居表；性能结论要在 4090 / 5090 上测。

## 6. fulda 5090：四个模型对的正确性与收益拆分（2026-12-16 16:25–16:33；用户：“你做一下  fulda 空的就测”）

作业 `fulda/run_fulda.sh`：开跑前 GPU 空闲（0 %，没有别的计算进程），exit=0，输出在 `fulda/out/`。各项都是冒烟规模。

- **P4.4 接入**：DPA4（JAX，`molink.jaxmlp.models.dpa4`）和 MACE-OFF24m（cueq uniform_1d，FP32）都按 `--shared-edges` 导出。
  - DPA4 E = 15837，用 openmm_dpa4c 在 CPU 上导出；与压实版 new_cubic_c2 的 CPU 参照逐位相同（`cpu_ref_compare_dpa4.txt`）。
  - MACE E = 15837，在 180 上 lower（`mace/export_180.sh`）；8 个 cue plan 与 fulda 上的对照模型（12-04 导出）逐行相同，只有库路径改指 fulda 本地盘副本。
  - 模型代码都没改。
- **大体系**：pair_mlp 2448 原子（cubic 水沿三个方向各复制一份，3 nm 盒子，截断内 56,904 对）。
  - 候选对来自 OpenMM 的截断邻居表（NonbondedForce cutoff 0.5，d_max 0.5）；在 180 上实测 1000 步，最大候选对数 399,768（`big/probe_counts.*`）。
  - 所以 C = 500,000、E = 72,000（都是约 1.25 倍余量）。两份导出的 CPU 参照逐位相同（`cpu_ref_compare_big.txt`）。

**正确性**（`out/check_*.json`；X = 各自挑边，Y = edge_builder + 1 个共享边模型，Y2 = 1 个 edge_builder + 2 个模型，Y2c = Y2 开并发）：

| 模型对 | X 对 CPU 参照 | X2 对 X | X 重复求值对 X | Y 对 X | Y2 对 2·X | Y2c 对 Y2 |
|---|---|---|---|---|---|---|
| pair_mlp 306 | 2.0e-6 | 2.3e-7 | 2.1e-7 | 1.8e-7 | 1.9e-7 | 1.8e-7 |
| pair_mlp 2448 | 7.1e-6 | 2.7e-7 | 2.7e-7 | 2.3e-7 | 2.3e-7 | 1.8e-7 |
| DPA4 306 | 3.8e-6 | 9.8e-7 | 5.2e-7 | 5.2e-7 | 3.9e-7 | 3.1e-7 |
| MACE 306 | （没有参照） | 2.9e-7 | 2.2e-7 | 2.9e-7 | 4.0e-7 | 1.8e-7 |

（都是相对力差 max|dF| / max|F|。）

- 脚本里的限值是 2·max(上面的各项, ε32·√n_edges)，四对全部 PASS。
- 后加的兜底下限 ε32·√n_edges 偏宽：MACE 没有参照，限值完全由它决定（3.0e-5）；pair_mlp 306 的限值也被它抬到 2.0e-5。
- 所以又按不加兜底的判据 2·max(X2 对 X, X 重复求值对 X) 核对了一遍：四对的 Y、Y2、Y2c 全部在限内。也就是说，共享边带来的差不超过同一模型自身波动的 2 倍。

**计时**（`out/bench_*.json`；每步 ms，5 轮交替取中位数；pair 和 MACE 每轮 1000 步，DPA4 每轮 300 步）：

| 模型对 | X1 | Y1 | X2 | Y2 | Y2c | Y2c 对 X2 |
|---|---|---|---|---|---|---|
| pair_mlp 306 | 0.192 | 0.170 | 0.347 | 0.288 | 0.224 | −36% |
| pair_mlp 2448 | 0.736 | 0.583 | 1.450 | 1.073 | 0.990 | −32% |
| DPA4 306 | 5.105 | 5.092 | 10.271 | 10.164 | 9.661 | −5.9% |
| MACE 306 | 1.904 | 1.885 | 3.766 | 3.709 | 3.409 | −9.5% |

**拆分**（X2 − Y2c = 换筛边实现 + 跨模块共享 + 并发，单位 ms/步）：

| 模型对 | 换筛边实现 X1 − Y1 | 跨模块共享 (X2 − X1) − (Y2 − Y1) | 并发 Y2 − Y2c |
|---|---|---|---|
| pair_mlp 306 | 0.022 | 0.038 | 0.064 |
| pair_mlp 2448 | 0.153 | 0.224 | 0.082 |
| DPA4 306 | 0.014 | 0.094 | 0.502 |
| MACE 306 | 0.018 | 0.039 | 0.300 |

结论：
- **对重模型，共享边表本身省得很少**：DPA4、MACE 的第二个模型只省 0.04–0.09 ms/步，约 1–2.5%，因为挑边在这两个模型里只占很小一部分。
- **轻模型加大体系时，共享边表才是大头**：pair_mlp 2448 原子、40 万候选对时，换筛边实现省 0.15 ms，共享再省 0.22 ms（第二个模型的边际成本从 0.714 降到 0.490 ms）。
- **重模型上收益主要来自并发**（DPA4 −0.50 ms、MACE −0.30 ms）。但并发不依赖共享：两个各自挑边的模型同样可以开并发，这一项（X2 开并发）没有测，所以并发那一列不能算作共享边带来的收益。
- 只测了 5090，没有测 4090；体系只有这两个大小。没有 CUDA Graph。

## 7. 补测：各自挑边 + 并发（X2c），把并发和共享分开（fulda 5090，2026-12-16 16:50–16:55；用户：“开干”）

`fulda/run_fulda2.sh`：开跑前 GPU 空闲，exit=0，输出在 `fulda/out2/`。六种配置在同一进程里交替，pair 和 MACE 每轮 1000 步，DPA4 每轮 300 步，共 5 轮，取中位数。X2c = 同一个 Force 里两个各自挑边的模型，`setConcurrentModules(true)`。

计时前在同一坐标下比 X2c 与 X2 的力：四组都在 2·(X2 对 2·X1) 以内（pair 2.0e-7 / 3.6e-7、2448 原子 2.3e-7 / 5.5e-7、DPA4 2.3e-7 / 9.8e-7、MACE 1.1e-7 / 5.1e-7），说明并发不改变结果。

| 模型对 | X2 | X2c | Y2 | Y2c | 不共享时的并发收益 X2 − X2c | 开并发后的共享收益 X2c − Y2c |
|---|---|---|---|---|---|---|
| pair_mlp 306 | 0.346 | 0.259 | 0.300 | 0.227 | 0.087 | 0.032（−12.5%） |
| pair_mlp 2448 | 1.412 | 1.321 | 1.086 | 0.983 | 0.091 | **0.338（−26%）** |
| DPA4 306 | 10.263 | 9.600 | 10.172 | 9.620 | 0.663 | −0.020 |
| MACE 306 | 3.754 | 3.416 | 3.702 | 3.423 | 0.338 | −0.007 |

（单位 ms/步。这一轮 X1、Y1、X2、Y2 与 §6 相差不超过 0.03 ms，DPA4 不超过 0.09 ms。）

结论（修正 §6）：
- **并发的收益与共享无关**：两个各自挑边的模型开并发，同样快 0.09 ms（pair）到 0.66 ms（DPA4）。§6 里“重模型上收益主要来自并发”这一条成立，但这部分不能算在共享边表头上。
- **开了并发之后，DPA4、MACE 上共享边表不再有收益**：X2c 与 Y2c 相差 −0.020 和 −0.007 ms，在各轮之间的波动范围内（DPA4 各轮相差约 0.06 ms，MACE 约 0.03 ms）。原因：各自挑边那一步在两条 stream 上并行，被另一边的模型计算盖住了；共享边表反而让两个模型都要等同一个 edge_builder。
- **轻模型、候选对多时共享仍然有用**：pair_mlp 2448 原子（40 万候选对），开并发后共享还能再省 0.338 ms/步（−26%）；306 原子时省 0.032 ms。
- 所以“共享还是重算”要看挑边成本占模型成本的比例，而且要和并发一起考虑。这正是复核第三批里“自动决定共享还是重算、串行还是并发”要解决的问题，现在有了实测依据。

## 8. 跨模块梯度传播：共享边向量（P4.1 / P4.3，2026-12-16；用户：“开干”）

设计见 `docs/MODULE_DATAFLOW_DESIGN.md` §10。数据流：
1. edge_builder（前向）同时写出边表和边向量 `vec`（float64，x_j − x_i，最小镜像）；
2. 每个模型（jax_mlp `shared_vec` 形式）只对 `vec` 求导，把 ∂E/∂vec 写进自己的共享缓冲；
3. edge_builder 的反向实例按 F_i += g、F_j −= g 汇总成力，用 2^32 定点加法，结果与顺序无关。

模型代码不改，导出时加 `--shared-vec --pair-capacity E`。

**CPU**（`cpu_ref_compare_vec.txt`）：
- 与压实版相比，能量逐位相同（306 原子 cubic、md 两个构型，以及 2448 原子）；
- 力相对差 2.1e-7 – 2.7e-7。这是压实版把力输出成 float32 的舍入；shared_vec 的参照力是在 float64 里汇总的。
- 单元测试 `test_shared_vec_gradient_matches_compact`。

**GPU 正确性**（180，2080 Ti，CUDA mixed，经 module_graph 入口；`vec_20261216T172540/vcheck_*.txt`，ALL PASS）：

| 体系 | X 对 CPU 参照 | X2 对 X | X 重复求值 | V1 对 X | V2（两个模型，梯度汇总）对 2·X | V2c 对 V2 |
|---|---|---|---|---|---|---|
| pair_mlp 306 | 2.0e-6 | 2.7e-7 | 1.8e-7 | 2.3e-7 | 2.3e-7 | **0（逐位相同）** |
| pair_mlp 2448 | 7.1e-6 | 2.7e-7 | 3.2e-7 | 2.7e-7 | 2.7e-7 | **0** |

- 判据不加兜底：2·max(X 对参照, X2 对 X, X 重复求值)。
- 能量与 X 的差：306 原子 1.9e-16（一个末位），2448 原子为 0。跑 200 步动力学之后仍一致。
- 开并发前后力逐位相同：反向是定点加法，而 pair_mlp 每条边的梯度只取决于这条边本身，与边的顺序无关。
- 负向用例：反向实例少接一个梯度，create 时拒绝；模型读 `vec` 而前向没写，建图时拒绝。

**计时**（fulda 5090，`fulda/out3/`，17:26–17:28，开跑时 GPU 空闲；每步 ms，5 轮交替取中位数）：

| 体系 | X1 | Y1 | **V1** | X2 | X2c | Y2 | Y2c | V2 | **V2c** |
|---|---|---|---|---|---|---|---|---|---|
| pair_mlp 306 | 0.199 | 0.174 | **0.147** | 0.345 | 0.255 | 0.295 | 0.222 | 0.205 | **0.183** |
| pair_mlp 2448 | 0.740 | 0.573 | **0.417** | 1.416 | 1.315 | 1.098 | 0.989 | 0.736 | **0.677** |

- 2448 原子、两个模型都开并发时：各自筛边 1.315 → 只共享边表 0.989（−25%）→ 共享边向量与梯度汇总 0.677（−49%）。
- 第二个模型的边际成本（2448 原子，不开并发）：各自筛边 0.676，共享边表 0.525，共享边向量 0.318 ms/步。
- 收益从哪来：
  - 模型里不再有“从坐标 gather、取最小镜像”这一步；
  - 也不再有 XLA 自动求导里“把梯度 scatter-add 回原子”这一步；
  - 两个模型的梯度在一次定点汇总里写回原子。
  - 前两项单模型也能拿到（V1 比 Y1 快 0.16 ms，306 原子快 0.03 ms），第三项随模型数增加。
### 8.1 DPA4 / MACE 走边向量路径（2026-12-16，用户：“开干 fulda 拿着”）

**导出**（`export_vec_heavy.sh`）：
- DPA4：E = 15837，在 kasuga01 CPU 上用 openmm_dpa4c 导出（`dpa4_vec/`）。CPU 参照与压实版相比，能量逐位相同（cubic、md 两个构型），力相对差 1.5e-7 / 3.0e-7，原因同上：压实版把力存成 float32（`cpu_ref_compare_dpa4_vec.txt`）。
- MACE-OFF24m（cueq，FP32）：E = 15837，在 180 上 lower（`mace/v_shared/`）。8 个 cue plan 与共享边表版 `mace_y` 逐行相同，只是库路径改指 fulda 本地盘副本（`fulda/models/mace_v/`）。

**正确性**（fulda 5090，`fulda/run_fulda4.sh`，输出 `fulda/out4/vcheck_*.txt`，都是 ALL PASS；判据同上，不加兜底）：

| 模型 | X 对 CPU 参照 | X2 对 X | X 重复求值 | V1 对 X | V2 对 2·X | V2c 对 V2 | 200 步后 V1 对 X |
|---|---|---|---|---|---|---|---|
| DPA4 306 | 3.9e-6 | 4.6e-7 | 4.3e-7 | 2.6e-7 | 2.8e-7 | 3.0e-7 | 6.7e-7 |
| MACE 306 | （没有参照） | 2.2e-7 | 2.7e-7 | 1.6e-7 | 1.5e-7 | 1.8e-7 | 2.9e-7 |

- MACE 没有 CPU 参照，所以限值只按 X2 对 X、X 重复求值来定（5.4e-7）；能量下限的边数取容量 E。
- 能量：DPA4 中 V1 与 X 相对差 4.4e-12，限值 1.5e-10；MACE 为 0。
- 两个负向用例在两个模型上都被拒绝。
- 这两个模型上，V2c 与 V2 的力不再逐位相同（3.0e-7 / 1.8e-7）。原因：V2c 和 V2 各自从邻居表建边表，边的顺序不同；DPA4 / MACE 内部要对邻居求和，换了顺序，末位就会不同。pair_mlp 每条边的梯度只取决于这条边本身，汇总又是定点加法，所以那里逐位相同。差值在噪声以内，与开不开并发无关。

**计时**（fulda 5090，`fulda/out4/bench_*.txt`，18:05–18:11，开跑时 GPU 空闲；每步 ms，5 轮交替取中位数；DPA4 每轮 300 步，MACE 每轮 1000 步）：

| 模型 | X1 | Y1 | V1 | X2 | X2c | Y2 | Y2c | V2 | V2c |
|---|---|---|---|---|---|---|---|---|---|
| DPA4 306 | 5.113 | 5.098 | **5.039** | 10.248 | 9.616 | 10.183 | 9.665 | 9.979 | **9.474** |
| MACE 306 | 1.905 | 1.886 | **1.809** | 3.754 | 3.415 | 3.705 | 3.427 | 3.553 | **3.305** |

- 单模型：V1 比 X1 快 0.074 ms（DPA4，−1.5%）、0.096 ms（MACE，−5.1%）。
- 两个模型开并发：V2c 比 X2c 快 0.142 ms（DPA4，−1.5%）、0.110 ms（MACE，−3.2%）。
- 各轮之间的波动：DPA4 约 0.05 ms，MACE 约 0.03 ms。上面这些差值都大于波动。
- 与只共享边表对比：开并发后只共享边表已经没有收益（X2c 对 Y2c，DPA4 −0.050、MACE −0.012 ms，见 §7）。边向量路径在开并发后仍有收益，因为省掉的是每个模型自己的坐标 gather 和梯度 scatter，这部分开并发也盖不住。
- 结论：在重模型上，边向量路径是稳定的小收益（1.5–5%）；在轻模型上是大收益（pair_mlp 2448 原子 −49%）。

## 4. 没做

- 共享更多几何特征（边向量、径向基）：需要模型适配器把这些作为输入，并处理跨模块的导数，这一步没做。
- （5090、DPA4 / MACE 见 §6；各自挑边 + 并发见 §7。）4090 没测。
