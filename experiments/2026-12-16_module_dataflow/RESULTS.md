# P3.1 / P3.2：模块间共享 GPU buffer 与模块依赖图（2026-12-16）

用户 2026-12-16 转来复核意见，并说“同意吧 继续往下干 我负责 之后的 git问题”。设计稿：`docs/MODULE_DATAFLOW_DESIGN.md`。

## 1. 做了什么

- **MOLINKForce 接口**（`projects/openmm-kokkos/src/MOLINKForce.{h,cpp}`，SWIG 同名）：
  - `addSharedBuffer(name, dtype, count)`
  - `addModuleOutput(name, m)` / `addModuleInput(name, m)`
  - `setModuleProducesForces(m, false)`
  - `getModuleOrder()`：做合法性检查，按 Kahn 拓扑排序给出执行顺序，同时就绪时取下标小的
- **CUDA 后端**（`backends/AbiToolSCuda.cpp`）：
  - 共享缓冲在第一次力评估时分配，清零一次；
  - 模块按拓扑序在同一条 stream 上 enqueue，共享缓冲按名字绑定（生产者 WRITE、消费者 READ）；
  - 不给力的模块不绑定 forces / energy，不分配力缓冲，也不参加 scatter；
  - create JSON 只对涉及共享缓冲的模块加 `shared_buffers` / `produces_forces`，其余模块的 JSON 逐字不变。
- **宿主中转**（`HostCalcMOLINKForceKernel`，CPU / Reference 平台）：同样的分配、绑定和顺序。
- **XML**：有共享缓冲时写版本 3（`<SharedBuffers>`、`<ModuleDataflow>`）；没有时照旧写版本 1 / 2。
- **测试模块** `sdk/examples/dataflow_probe`：
  - `geom` 产出每原子 (r, u)，不给力；
  - `harm` 读共享缓冲，算 Σ k·r²/2；
  - `harm_direct` 用同一个设备函数在模块内现算 (r, u)。
- **Python 入口** `molink.forces` 的 `module_graph`（清单 + builder）：实例写模块列表、共享缓冲和读写关系，`molink run` / `attach()` 可以直接用。
- **构建**：`projects/openmm-kokkos/build/df-20261216T140326/`（kasuga01 编译，Kokkos sm_75，同 B6 的配置）。

## 2. 验收（180，2080 Ti；`runs/20261216T140326/`）

| # | 内容 | 结果 |
|---|---|---|
| D1 | 9 种非法声明：缺生产者、两个生产者、环、重名、标准名、同模块既读又写、非 abi.module、未声明的缓冲、不支持的 dtype | 全部报错，消息点名缓冲和模块（`check.txt`） |
| D2 | 顺序 | A（消费者是模块 0、1，生产者是模块 2）为 [2, 0, 1]；不声明共享缓冲时为 [0, 1] |
| D3 | CUDA single / mixed / double、Reference；初态、换坐标、再换回 | 经共享缓冲（A）与模块内现算（B）的力、能量逐位相同；A 对 CustomExternalForce 参照的力相对误差 8.0e-8 – 1.3e-7（限 1e-5，依据是 float32 的 eps）；重复计算逐位相同 |
| D4 | 回归：test_multi_module_cuda、test_neighbor_pairs_cuda、test_abi_module_cuda、test_molink_serialization_cuda | 新旧构建（旧 = b6-20261127T102558）输出相同（`cpp_summary.txt`） |
| D5 | XML | 版本 3 存、读、再存逐字相同，读回后顺序和数值不变；没有共享缓冲时仍是版本 2 |
| E2E | `module_graph` 入口（`run_e2e.sh`，`e2e/`） | attach 后顺序为 [2, 0, 1]，力相对误差 ≤ 9.6e-8；坏图在 attach 时以 ValueError 报出（“reads shared buffer 'geom_r', which no module writes”）；`molink run` 连续 800 步与 400 步加续跑的 energies.csv 逐字节相同 |

另：geom 没有设 produces_forces = false 时，模块在 create 时拒绝，报错原文经 `molink_module_create_error` 带出来。

MOLINK 单元测试：`tests/test_forces_module_graph.py` 8 passed。

## 2b. P3.3：按依赖图自动分配 stream 和 event（构建 `df-20261216T142058`，180）

- `MOLINKForce::setConcurrentModules(true)`（CUDA，`abi.module`）：
  - 每个模块一条 non-blocking stream 和一个 event；
  - gather 和邻居表转换之后记一个起始 event；
  - 每个模块先等起始 event 和它所有生产者的 event，再 enqueue；
  - scatter 之前主 stream 等齐所有模块；下一次 gather 也因此排在这些模块之后。
  缺省 false，这时行为不变；XML 只在打开时写 `concurrentModules`。
- 验收 D6（`runs/20261216T142058/check.txt`，共 66 项 PASS，0 FAIL）：CUDA single / mixed / double 下，A（共享缓冲）和 B（互不依赖）两种组合，开不开并发结果逐位相同；跑 200 步动力学之后仍逐位相同。XML 往返保留这个开关。D1–D5 与 4 个 C++ 回归照旧通过。
- 冒烟计时（`bench.py`，一个 Force 挂 4 个互不依赖的 harm_direct 模块，只有这个力，Verlet，mixed，2000 步，串行和并发交替 5 轮，取中位数）：

| N | 单 stream ms/步 | 并发 ms/步 | 变化 |
|---|---|---|---|
| 65,536 | 0.3676 | 0.2232 | −39% |
| 4,096 | 0.0717 | 0.0471 | −34% |

  这是偏有利的情形：harm_direct 的能量归约是单 block，只用 1 个 SM，串行时 4 个归约排队，并发时可以同时跑。真实模块如果单个就把 GPU 占满，收益会小得多，没有测过。

## 3. 顺带发现（都不是这次改出来的）

- **OpenMM 8.5.2 的 XML 读取**：属性值以 `&quot;}` 结尾时（例如 config `{"a": "b"}`）会丢掉最后的 `}`。旧构建 b6 同样复现。OpenMM 自己的 Force 名字设成 `{"a": "b"}`，读回来是一串乱码（`'&}\udcdf$\nV...'`）。check.py 里给这种 config 末尾加了空格绕开。**以字符串值结尾的模块 config，经 XML 存读后会损坏**，要用 XML 存 System 的人需要知道这一点。
- **NFS 读到旧内容**：kasuga01（`nocto`、6 小时属性缓存）读 180 刚写的结果文件，会读到旧内容；180 也读到过本机刚改的脚本的旧版本。现在的做法：在 180 上 `md5sum` 核对脚本，结果经 ssh 在 180 上读，或者在本机用 `dd iflag=direct` 读。

## 4. 没做

- 动态大小的共享缓冲、跨 Force 共享、显存复用（P2.2）、CUDA Graph（P3.5）；宿主中转仍是单 stream。
- 真实 ML 模块（jax_mlp、KERNELCRAFT 模块）还没有读写共享缓冲：它们的 create / bind 要认新的名字（P3.4 / P4）。
