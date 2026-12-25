# 模块间共享 GPU buffer 与模块依赖图（P3.1 / P3.2）设计稿

> **状态（2026-12-16）**：Claude 起草并实施。用户 2026-12-16 转来复核意见，并说“同意吧 继续往下干 我负责 之后的 git问题”。复核里给的施工顺序原文：“修掉续跑配置漏洞 → 完成 SegmentRunner 调度 → GPU buffer 共享 → 模块依赖图 → 自动异步执行 → 跨模块编译优化”；示意图是“Coordinates → Shared Neighbor List → Shared Geometry → A / B / C → Force Reduction → OpenMM”。
> 本稿推翻 `docs/MULTI_MODULE_FORCE_DESIGN.md` §2 的一条“不做：模块之间互读输出”。当时 openmm-ES 说先不需要，现在主线需要。
> **已实施，验收通过（2026-12-16，180）**：见 `experiments/2026-12-16_module_dataflow/RESULTS.md`。构建 `projects/openmm-kokkos/build/df-20261216T140326`。Python 入口 `molink.forces` 的 `module_graph`。

## 必读

| 文件 | 为什么读 |
|---|---|
| `docs/MULTI_MODULE_FORCE_DESIGN.md` §3 | 一个 Force 挂 K 个模块：共享 gather、scatter、邻居表；本稿在它上面加模块间数据通道 |
| `docs/ABI_MODULE_LOADER_DESIGN.md` §2.3、§2.4 | 标准缓冲区表与 create JSON；本稿只往里加名字和可选键 |
| `MOLINK_ARCHITECTURE_DESIGN_v0.1.md` §6.2、§7.3 | Buffer / Edge IR；“所有 buffer 生命周期显式声明”“共享已约定的 stream / event / memory pool” |
| `projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp` | 现行实现 |

## 1. 要解决的问题

现在一个 MOLINKForce 里的 K 个模块共享坐标和邻居表，但模块之间不能传数据。两个 ML 势要用同一份几何特征（距离、单位向量、径向基），只能各算一遍；一个物理修正项要读另一个模块的中间量，只能把两者写进同一个 `.so`。
复核意见里的目标是：独立开发的模块通过明确的数据契约共享中间结果，由 runtime 负责依赖、显存、同步和生命周期。

## 2. 接口（`MOLINKForce`，C++ 与 SWIG 同名）

```cpp
MOLINKForce f("abi.module");
f.setModuleLibrary("libgeom.so");                        // 模块 0:几何(只产出中间量)
int a = f.addModule("libmlp_a.so", cfgA);                // 模块 1、2:消费者
int b = f.addModule("libmlp_b.so", cfgB);
f.addSharedBuffer("geom_r", "float32", 4 * n_atoms);     // P3.1:runtime 持有的设备缓冲
f.addModuleOutput("geom_r", 0);                          //   模块 0 每次 enqueue 写满它
f.addModuleInput("geom_r", a);                           //   模块 1、2 读它
f.addModuleInput("geom_r", b);
f.setModuleProducesForces(0, false);                     // 模块 0 不给力和能量
std::vector<int> order = f.getModuleOrder();             // P3.2:{0, 1, 2}(生产者在前)
```

- `addSharedBuffer(name, dtype, count)`：dtype 取 `float32`、`float64`、`int32`、`uint8`，count ≥ 1（元素个数）。名字在一个 Force 内唯一，并且不能与标准缓冲区重名（positions、forces、energy、globals、particle_params、box、tables、neighbor_pairs、neighbor_counts）。
- `addModuleOutput(name, module)` / `addModuleInput(name, module)`：缓冲必须已经声明。同一模块对同一缓冲不能既读又写，也不能重复声明。
- `setModuleProducesForces(module, false)`：这个模块不绑定 `forces` / `energy`，也不参加 scatter。缺省是 true，与现行行为相同。
- `getModuleOrder()`：做合法性检查并返回执行顺序（见 §3）。建 Context 时也会调用它，出错就抛异常。
- 只有 `abi.module` 后端可以用；其他后端调用这些方法会抛 OpenMMException。建 Context 之后不能再增减。

## 3. 依赖图与执行顺序（P3.2）

- 节点是模块，边是“生产者 → 消费者”（每块共享缓冲一条或多条）。
- 合法性检查：
  - 每块被读的缓冲恰好一个生产者；
  - 声明了却没人写、也没人读的缓冲允许存在（只占显存），不报错；
  - 有人写、没人读的缓冲允许存在（例如调试输出）；
  - 有环就报错，报出环上的模块下标和缓冲名。
- 顺序：Kahn 拓扑排序，同时就绪时取模块下标小的先执行。所以不声明任何共享缓冲时，顺序就是模块下标顺序，与现行行为逐位相同。
- 同步：现阶段所有模块在同一条 stream 上按这个顺序 enqueue，靠 stream 内的先后保证生产者写完、消费者再读。多 stream / event 是 P3.3，届时直接用这张图。

## 4. 语义与生命周期（P3.1）

- 共享缓冲由 runtime 在第一次力评估时分配（OpenMM context 里的 CudaArray），分配后清零一次；Context 存在期间地址不变。
- 每次 enqueue 前按名字绑定（规则 B1 不变：模块只用本次 bind 给的指针，不缓存）：
  - 生产者拿到 `{name, ptr, nbytes, DEVICE, WRITE}`；
  - 消费者拿到 `{..., READ}`。
- **生产者每次 enqueue 必须写满整块**（同 `forces` 的规则）。runtime 不在两次力评估之间清零。
- 时间语义：同一次力评估内，消费者读到的就是生产者本次写的值（`same_step`）。
- create JSON：只有在模块声明了共享缓冲，或者 produces_forces = false 时，才加这两个键（其余模块拿到的 JSON 逐字不变，`molink_abi_module` 仍为 1）：
  ```json
  "shared_buffers": {"inputs": [{"name": "geom_r", "dtype": "float32", "count": 4096}], "outputs": []},
  "produces_forces": false
  ```
  模块可以在 create 时核对个数和类型。
- CPU / Reference 宿主中转（`HostCalcMOLINKForceKernel`）：同样的分配、绑定和顺序（共享缓冲用 cudaMalloc，清零一次）。
- XML：有共享缓冲或者有 produces_forces = false 时写版本 3，新增 `<SharedBuffers>`，每个模块存 `<Inputs>` / `<Outputs>` 和 `producesForces`；其余情况照旧写版本 1 / 2，输出逐字不变。

## 5. 验收

| # | 内容 | 判据 |
|---|---|---|
| D1 | 合法性（纯 C++ / Python，不用 GPU） | 缺生产者、两个生产者、环、重名、与标准名冲突、同模块既读又写、非 abi.module 后端：都在声明或建 Context 时报错，消息点名缓冲和模块 |
| D2 | 顺序 | 不声明共享缓冲：顺序 = 下标顺序；消费者下标在前、生产者在后：生产者先执行 |
| D3 | 数值（2080 Ti，CUDA single / mixed / double；Reference） | 几何模块（不给力）产出每原子 (r, u)，两个消费者各算 Σ k·r²/2、Σ c·r⁴/4。与 CustomExternalForce 参照比：力误差 ≤ 同一 float32 模块（abi_probe）对参照的误差量级；同一输入重复算逐位相同 |
| D4 | 回归 | 现有 C++ 测试（test_multi_module_cuda、test_abi_module_cuda、test_neighbor_pairs_cuda、test_molink_serialization_cuda）新旧构建输出相同（时间行除外）|
| D5 | XML | 版本 3 存、读、再存逐字相同；没有共享缓冲时仍是版本 1 / 2 |

## 7. P3.3：按依赖图自动分配 stream 和 event（2026-12-16 追加，已实施）

- 开关：`setConcurrentModules(bool)`，缺省 false。只对 `abi.module` 的 CUDA 平台生效，宿主中转不变。
- 每个模块一条 non-blocking stream 和一个不计时的 event，第一次力评估时在 OpenMM context 里创建。
- 每次力评估：
  - 主 stream 做完 gather 和邻居表转换后，记起始 event；
  - 按拓扑序，每个模块先在自己的 stream 上等起始 event 和它所有生产者的 event，再 bind / enqueue，然后记自己的 event；
  - 主 stream 等齐所有模块的 event，再 scatter。
- 正确性：scatter 合并力的顺序不变（按模块下标做整数加法），所以结果与单 stream 逐位相同。所有模块汇合回主 stream 之后才轮到下一次 gather，所以坐标和共享缓冲不会在读的时候被改写。
- 要求：模块只在给它的 stream 上排工作（规则同 `ABI_MODULE_LOADER_DESIGN.md` §2.7）。

## 8. 多个 ML 模型共享一份边表（P4，2026-12-16 追加，已实施）

- 生产者 `sdk/modules/edge_builder`（不给力）：
  - 读本 Force 的邻居表（恰好一张，d_max ≥ rcut）；
  - 按 `molink.jaxmlp.export` 的 select() 同样的判定，挑出 r < rcut 的无序对；
  - 按候选对原来的顺序稳定压实，写进 `edges` int32[2E] 和 `ecount` int32[2] = (边数, 溢出标记)。
  - config：`{"rcut_nm", "capacity": E, "edges": <名字>, "count": <名字>}`。
- 消费者 jax_mlp 的 `form = shared_edges`（导出时用 `--shared-edges --pair-capacity E`）：
  - 输入为 (pos, edges, ecount, box, [globals])，能量函数同按边压实路径；
  - 不要邻居表；溢出经 flag 读回后报错。
- 同一组边下，与按边压实形式在 CPU 上逐位相同；GPU 上的差与邻居表转换顺序带来的波动同量级。结果见 `experiments/2026-12-16_shared_edges/RESULTS.md`。
- 没有共享边向量、径向基这类特征：消费者照旧从坐标重算边向量，导数留在每个模型内部，不需要跨模块反传。

## 9. 共享缓冲的语义契约（P3.6，2026-12-16 复核后追加，已实施）

只核对 dtype 和 count 不够：生产者 cutoff 0.4、消费者 cutoff 0.5 时，消费者会漏算相互作用，而且不报错（复核者的 CPU 反例）。

- 模块可选导出 `const char* molink_module_buffer_contract(const molink_module*, const char* buffer)`，返回扁平 JSON 对象（值只能是字符串、数或布尔），没有就返回 NULL。生产者报它写出的语义，消费者报它要求的语义。`abi.h` 不改，没有这个符号的模块照旧可用。
- runtime（CUDA 后端和宿主中转）在全部模块 create 之后，对每块被读的缓冲比对：
  - 消费者给了契约时，生产者也必须给，而且消费者的每个键在生产者里都有、值相等。数按 1e-12 相对容差比，同 d_max 检查，因为两边都是配置值；字符串、布尔逐字比。
  - 不满足就拒绝建 Context，报出缓冲、模块、键和两边的值。
  - 消费者不给契约时不比对（它接受任何内容）。
- 比对在插件里做，不在 Python 入口里，所以直接用 MOLINKForce 也绕不过去。
- 边表的键（edge_builder 给出，jax_mlp shared_edges 要求除 order 以外的各项）：
  - kind = molink.edges/1、rcut_nm、periodic、n_atoms；
  - atoms：all（邻居表是全部原子对自身，group B 为空）或 group；
  - direction = unordered_ij、order = candidate、capacity = E。
  - 边数缓冲：kind = molink.edges.count/1、capacity。
- 往后共享边向量、径向基等特征时（P4.1、P4.2），在同一套键上加单位、布局、基函数参数等。HamiltonianIR 可以拿这些契约做静态核对（还没接）。

## 10. 跨模块梯度传播：共享边向量（P4.1 / P4.3，2026-12-16，用户：“开干”；已实施，验收见 `experiments/2026-12-16_shared_edges/RESULTS.md` §8）

依据：只共享离散的边表，对重模型帮助有限（`experiments/2026-12-16_shared_edges/RESULTS.md` §7）；要在重模型上有收益，得共享可微的计算。这样一来，力就必须跨模块回传。

- 前向：edge_builder 多一个可选输出 `vec`（config `"vectors": <名字>`）：float64[E·3]，第 k 条边 vec = x_j − x_i，最小镜像的算法同 select（float32 坐标相减后转 double，再按 inv3 取镜像）。空槽写 0。
  - 契约：kind molink.edge_vectors/1、units nm、definition x_j-x_i、pbc minimum_image、n_atoms、capacity。
- 模型：jax_mlp 新形式 `shared_vec`（导出时 `--shared-vec --pair-capacity E`）。
  - 签名：(edges i32[E,2], ecount i32[2], vec f64[E,3], [globals], forces_in, energy_in, flag_in, gvec_in) → (forces = 0, energy, flag, gvec = ∂E/∂vec)。
  - 能量函数用按边路径里那一份 edges()（无序对展开成两条有向边，vec 和 −vec），只是 d 换成输入的 vec，所以对 vec 求导时 JAX 会把 −vec 那半一起算进去。
  - 模型读 edges / ecount / vec，写自己的 `gvec`（float64[E·3]，契约 kind molink.edge_vectors.grad/1、capacity）。forces 写 0，能量照常经 energy 输出。
- 反向：edge_builder 的 `"role": "backward"` 实例读 edges / ecount 和若干 gvec（config `"grads": [...]`，按列出的顺序）：
  - F_i += Σ g_e，F_j −= Σ g_e（vec = x_j − x_i，所以 ∂E/∂x_j = g、∂E/∂x_i = −g，F = −∂E/∂x）；
  - 用 2^32 定点原子加累加，结果与边的顺序和线程调度无关；能量写 0。
- 图：edge_builder(前向) → [模型 A, 模型 B, …] → edge_builder(反向)，靠拓扑序保证反向在全部模型之后。模型之间互不依赖，可以开并发。
- 这一步只共享边向量本身。几何量是 x_j − x_i 的线性函数，没有真正的计算可省；它的作用是把“特征前向 → 各模型 → 梯度汇总回原子”这条路打通，往后共享径向基等更重的特征（P4.2）沿用同一套缓冲和契约。

## 11. 同源与梯度契约（2026-12-22 复核后追加，已实施）

§9 逐块比对，只保证每块缓冲自己的含义对，不保证几块缓冲互相对应：edges_A、count_A 配 vec_B 时，kind、容量都相同，会被放行，算出的力是错的。

- **`edge_set`**：值是边表缓冲的名字（一个 Force 内唯一），表示“本缓冲第 k 行对应那张边表的第 k 条边”。
  - edge_builder 前向：edges、count、vectors 都报自己的边表名。
  - 模型（jax_mlp）：对 edges、count、vec 都要求等于自己所读边表的名字；写出的 gvec 也报这个名字。
  - edge_builder 反向：对 edges、count 和每个 gvec 都要求等于自己所读边表的名字。
  - 比对沿用 §9 的逐键规则。以后按边排列的共享特征（径向基等）也要带这个键。
- **`reduce: "once"`**：生产者写的是要汇总成力的量（∂E/∂vec）。必须恰好有一个读它的模块也声明这个键；0 个时力会丢失，2 个时力会重复计，都拒绝建 Context。只读来分析的模块不声明这个键，不计数。 只观测的模块（`setModuleObserveOnly`）的汇总也不计数；汇总用的权重必须等于生产者模块的权重（2026-12-22，`DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md` §4）。
- 梯度契约另加 units = kJ/mol/nm、definition = dE/d(x_j-x_i)。
- 验收见 `experiments/2026-12-22_edge_provenance/RESULTS.md`。

## 12. 不同 cutoff 共用一张边表（P4.5，2026-12-22，已实施）

- edge_builder 按最大的 cutoff 筛边，边表契约带 `superset_allowed: true`。
- 模型用 `molink.jaxmlp.export --superset-capacity S` 导出：S 是共享边表的容量（meta `pair_capacity`），模型在图内按自己的 cutoff 挑边，压实到 `--pair-capacity`（meta `model_pair_capacity`）；契约带 `accepts_superset_rcut: true`。
- 比对规则：只有两边都声明时，才允许生产者的 `rcut_nm` 大于消费者的；生产者更小、或任何一边没声明，照旧拒绝。其余键不变。
- 梯度仍经同一个反向实例汇总：没被挑中的边梯度为 0。
- 静态版本（不建 Context）：`hamiltonianir.plugins.check_buffer_contracts`，规则与插件相同，`molink.compose` 用它。
- 验收见 `experiments/2026-12-22_compose/RESULTS.md`。

## 13. 几个区域模型共用一张边表（P16，2026-12-23；2080 Ti 验收通过）

- 边表契约的 `atoms`：全部原子是 `all`；一组原子内部自配时是升序区间 `"0-21,50"`；两组之间仍是 `group`。
- 插件在有共享输出的模块的 create JSON 里，给单组邻居表多写一个 `a_atoms`（同样的区间串），edge_builder 照报。
- 区域模型（`export --region … --shared-edges / --shared-vec --superset-capacity S`）在图内只挑两端都在区域里的边；契约的 `atoms` 是自己的区域，另带 `accepts_superset_atoms: true`。
- 比对规则：两边都声明（生产者 `superset_allowed`）时，生产者的原子集合可以更大，不能更小。插件和 `check_buffer_contracts` 同一规则。
- 旧插件或旧 edge_builder 遇到区域模型会拒绝建 Context。

## 6. 不做（这一步）

- 动态大小（按邻居对数变化）的共享缓冲：先用固定容量；溢出与扩容的约定等有真实用户再定。
- 跨 Force 共享；缓冲别名与显存复用（P2.2）；CUDA Graph（P3.5）。多 stream / event 见 §7。
