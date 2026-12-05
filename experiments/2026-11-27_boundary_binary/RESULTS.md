# 段边界二进制：molink 侧补丁（C1 + C2），2026-11-27

接口约定：openmm-ES `docs/design_boundary_binary.md`，全文已读。用户原话经 openmm-es-36 转述，本窗口没有直接收到：
- "两边 不能 就准备 好补丁吗。。。反正两边都开着窗口 只要补丁到位打上"
- "如果c++快 那就c++  啥语言其实十分无所谓了 现在"

**部署更新（2026-11-30）**：C1–C3 已于 11 月 27 日合入运行目录，PBS 33940 已结束。B6 独立构建与生产作业使用的 `204854` 构建分别见 [当前交接](../../docs/HANDOFF_2026-11-30.md)。以下实验保留各自测试时的构建和测试记录。

## 0. 文件

| 路径 | 是什么 |
|---|---|
| `overlay/molink/` | 整个 `molink` 包的副本（不含 `__pycache__`），改了下面 7 个文件。测试时放在 PYTHONPATH 最前面 |
| `patch.diff` | 相对线上的 diff：7 个 runtime 文件，加上 tests/runtime 下 2 个改过的文件和 1 个新文件 |
| `tests_runtime_copy/` | `tests/runtime` 的副本，含改过的 2 个测试和新的 `test_boundary_binary.py` |
| `bench_protocol.py`、`bench_protocol_181.txt` | 协议编解码计时 |
| `tests_overlay.txt`、`tests_overlay_mw_np.txt`、`tests_baseline.txt` | 测试输出 |

## 1. 改了什么

| 文件（`molink/runtime/` 下） | 改动 |
|---|---|
| `transport/protocol.py` | 表可以是 1-D float64 ndarray，list 照旧接受。RESULT.parameters、READY.target 两个字段的 dict 树里，任何 ndarray 都走帧；list 只在顶层走帧，和以前一样，所以 list 表的线上格式不变。Sidecar 状态（HELLO.resume_state、READY.state、CHECKPOINT_DONE.state）里 `lanes.method.last_target` 的 ndarray 也走帧，编码时只复制通往它的那条路径，不改动活的状态。`decode` 返回只读的 `np.frombuffer`，bytes 帧不再多拷一次，也不再 `.tolist()`。新增 `same_value()`：dict 逐键递归；只要有一边是 ndarray，就用 `np.array_equal`；其余照旧 `==`。非有限值照旧报错（与原来 `allow_nan=False` 一致）；非 float64 或非 1-D 的数组报错 |
| `worker.py` | 第 346 行改用 `same_value`。`_snapshot`：先把 dict 树里的 ndarray 拷出来（做有限值检查），其余部分照旧走 JSON 来回，最后放回去，所以非数组部分的结果和以前逐字相同。results 日志在没有 summary 时写 `parameters`，ndarray 先转成 list，日志文本和以前一样 |
| `multi.py` | 第 321 行改用 `same_value` |
| `client.py` | strict 模式下"重放的 RESULT 不一致"的检查，改用 `same_value`（原来是元组 `!=`，ndarray 会让它报错） |
| `sidecar_runner.py` | 第 195 行改用 `same_value`。新增 `_checkpoint_arrays`：把 `sidecar.tables` 和 `sidecar.state.lanes.method.last_target` 里的 ndarray 拷出来，JSON 里留 `{"$npz": "a<k>"}`，并写 `sidecar.tables_file`。`_resume` 先用 `_load_checkpoint_arrays` 把表放回去；没有 `tables_file` 的旧 state.json 不受影响 |
| `segment.py` | 新增 `tables_file(step)`，即 `tables_<step>.npz`。`_write_checkpoint` 的写入顺序是 `.chk`、`tables_<step>.npz`（tmp 加 rename）、`state.json`；state.json 最后写，它才使这次 checkpoint 生效。旧 checkpoint 剪枝时 `.npz` 跟 `.chk`、`state_<step>.json` 一起删；`resume_from` 删除更新的时间线时也删 `.npz`。新增默认钩子 `_checkpoint_arrays` → `{}`，非 Sidecar 的 run 写出的 state.json 和以前一样 |
| `reference_methods.py` | 新增 `round_probe_np`（RoundProbe 的 ndarray 版，仅供测试） |

语义不变：表的值只是换了容器（float64），续跑时不重算表，只改存法；没有改任何判据或阈值。

## 2. 测试（181 CPU，`openmm_dev` 的 python，只运行）

| 测试 | 结果 |
|---|---|
| 线上代码，`tests/runtime` | 32 passed（`tests_baseline.txt`，32 个点、无 F） |
| 副本，`tests_runtime_copy` 全部 | **40 passed**：原有 32 项，其中 2 项按 C1 更新断言（decode 返回 ndarray，改成逐位比较）；新增 8 项（`tests_overlay.txt`） |
| 副本，`MOLINK_TEST_ROUND_METHOD=round_probe_np` 跑 multiwalker | **6 passed**：Sidecar 杀掉重启、HELLO 带状态重同步、单个 walker 重连、STATE_CONFLICT、async 重启，表都是 ndarray（`tests_overlay_mw_np.txt`） |

新增的 8 项（`test_boundary_binary.py`）覆盖：
- ndarray 表的编解码逐位一致，包括 -0.0、次正规数、嵌套的每 walker 目标；
- 状态里的表在 3 种消息中走帧，且不改动活的状态；
- `same_value` 的语义；
- `_snapshot` 保留数组、在拍快照时就复制；
- checkpoint 的 `.npz` 写入、剪枝（keep 1 和 keep 2）、续跑读回逐位一致；旧格式（list）不写 `.npz`，读回后不变。

## 3. 计时（181 CPU，G2 大小的表，302 × 763 = 230,426 个格点；中位数，20 次；`bench_protocol_181.txt`）

| | 编码 | 解码 |
|---|---|---|
| 线上（list） | 10.00 ms | 3.32 ms（返回 list） |
| 补丁，Sidecar 给 ndarray | **0.23 ms** | **0.007 ms**（返回 ndarray） |
| 补丁，Sidecar 仍给 list | 9.94 ms | 0.01 ms |

checkpoint 部分没在真实 state 上计时（openmm-ES 已量过拆账：G2 在 181 上表约占 570 ms 中的 420 ms），留给联合验收。

## 4. 原合入与联合验收计划

1. 把 `overlay/molink/runtime/` 下 7 个文件拷回 `molink/runtime/`；`tests_runtime_copy/` 下 3 个测试文件拷回 `tests/runtime/`。拷之前先和线上逐个比较，确认线上这段时间没被别人改过。
2. 按约定 §验收：G2 真实 `api.Job` 开 DeterministicForces 跑 2,000 步，逐字节对比；用旧格式和新格式的 checkpoint 各续跑一次；跑两边的测试；在 fulda 上计时（用 fulda 先问用户）。
3. 测试时：`PYTHONPATH=<async 构建>/python:<openmm-ES 覆盖>/src:/home/ruigengji/molink/experiments/2026-11-27_boundary_binary/overlay`。

## 未确认（Claude 推断）

- 帧数据来自 zmq 的 bytes，解码出的数组是只读的。如果 openmm-ES 的 `set_table` / `CommitTarget` 会原地改传入的数组，就会报错。约定里写的是"收 ndarray"，没写会不会改。
- state.json 里不再有表，openmm-ES `analysis/opes_dg.py` 读的是 `sidecar.state.lanes.method.method`，不受影响。别的工具如果直接读 `sidecar.tables` 或 `last_target`，要改成先读 `tables_file`。
- multi-walker 的 `per_walker_targets`（string 方法）的嵌套 dict 已覆盖；更深的嵌套和 list 里的数组没覆盖，遇到时 `json.dumps` 会直接报错，不会悄悄出错。

## 5. 方案 B 的配合（2026-11-27 追加；openmm-ES `docs/design_opes_gpu_table.md` 已全文读，B2 / B6）

来由：openmm-es-36 转述，用户定了方案 B（"先走 b … 先写设计稿"，对 D1–D6 回"可"；本窗口没有直接收到）。请 molink 在副本里备好两件事：
- B6：只上传改过的段；
- C2：嵌套 dict 里的 ndarray 也要存进 npz。

### 5.1 协议：多维数组也走帧（B2）

- 原来的补丁只收 1-D 数组。方案 B 的 kernel 是二维的 n × (1+2d)，`encode` 会报错，所以改了。
- 现在 float64、ndim ≥ 1 的数组都走帧。占位符：1-D 照旧是 `{"$frame": k}`；多维写成 `{"$frame": k, "shape": [...]}`，解码时核对元素个数，再 reshape。
- 嵌套 dict 原本就会递归，npz 也保留形状，所以 C2 的"嵌套 dict 里的 ndarray"不用另改。
- 测试：副本 **43 passed**（新增 3 项：kernel 字典 n = 11,609 / 1 / 0，依次走 RESULT 帧、CHECKPOINT_DONE 帧、快照、npz 续跑，逐位一致；shape 不对时拒收）；multiwalker 用 ndarray 表 6 passed。

### 5.2 插件：只传改过的段（B6）

源码直接改在 `projects/openmm-kokkos/src/`，改前的快照在 `src_before_b6/`。新构建是 `build/b6-20261127T102558`；`async-20261124T204854` 没动。

| 文件 | 改动 |
|---|---|
| `MOLINKForce.h/.cpp`、`python/molinkforce.i` | 新增 `setTableValuesRange(index, offset, values, module = 0)`，越界报错；新增 C++ 侧只读的 `getTableValuesRef`，不导出给 Python |
| `CudaCalcMOLINKForceKernel.h/.cpp` | 镜像 `hostTables` 加 `tablesUploaded` 标志：第一次整体上传，之后每张表用 memcmp 找出逐位不同的 [lo, hi)，用 `uploadSubArray` 只传这一段；直接读 Force 里的存储，不再经过临时 vector |

180 冒烟（2080 Ti，`run_b6.sh`、`b6_check.py`；PID 记在 `pids.txt`；输出 `runs/20261127T102558/`，exit 0）：
- `b6_check.py`：**全部 PASS**。每一项都和"用同一张最终表新建的 Context"比，能量和力逐位相同：
  - 只改中间一段；
  - 整表写、只改远处或第一个元素；
  - 没改就 update；
  - 两个 Context 共用一个 Force（只更新 A 时 B 仍是旧表）；
  - M-B 两个模块各一张表，只改其中一个或两个都改；
  - 开异步执行；
  - 三种越界报错。
- 已有的 4 个 C++ 测试，新旧构建输出相同：
  - XML 字节数只差构建目录名的长度；
  - `test_abi_module_cuda` 121 PASS、`test_molink_serialization_cuda` 9 PASS。这两项第一次跑时我漏设了 `MOLINK_TOOL_S_CUDA_LIB`，新旧构建同样失败；补上后重跑全部通过（`rerun_tool_s.sh`，`*_tools.txt`）。
- 计时（表长 327,683 个 double ≈ 2.6 MB，每次只改前 58,048 个 ≈ 0.46 MB，即 G2 的 kernel 量；中位数 of 20；单次力评估本身约 0.08 ms）：

| | 写表 | update + 一次力评估 |
|---|---|---|
| 旧构建：整表 `setTableValues` | 0.422 ms | 0.531 ms |
| 新构建：`setTableValuesRange` | **0.060 ms** | **0.282 ms** |

  2080 Ti 上合计每次约 0.95 → 0.34 ms。5090 没测。

## 6. C3：Sidecar 状态里任意位置的 ndarray（2026-11-27 追加）

来由：openmm-es-21 转述"用户说'继续做'"，本窗口没有直接收到。OPES 的 `state()["kernels"]` 改成 n × (1+2d) 的 ndarray；composite 的状态是各分量的状态嵌套在一起，所以数组会出现在更深的 dict 里。

| 位置 | 改动 |
|---|---|
| `transport/protocol.py` | HELLO.resume_state、READY.state、CHECKPOINT_DONE.state：整棵 dict 树里的 ndarray 都走帧（多维的带 shape），不再只认 last_target；编码时复制一份 dict 树，不动活的状态；去掉只取 last_target 的辅助函数 |
| `sidecar_runner.py` | `_checkpoint_arrays` / `_load_checkpoint_arrays` 对整个 `sidecar.state` 树生效。新增公开函数 **`read_checkpoint_state(path) -> dict`**：读 state.json 或 state_<step>.json，把同目录 `tables_<step>.npz` 里的数组装回 `sidecar.tables` 和 `sidecar.state` 的任意位置，返回整个 state dict；早于 2026-11-27 的旧文件原样返回 |
| `worker.py` | `_snapshot` 本来就递归所有 dict（任意深度），不用改 |

数组放在 list 里不支持，`json.dumps` 会直接报错，不会悄悄出错。

测试：副本 **47 passed**。新增 4 项：状态任意位置的数组在三种消息里往返、快照、整树存 npz、`read_checkpoint_state` 读新旧两种文件。multiwalker 用 ndarray 表 6 passed。

### 6.1 openmm-ES 的全栈计时（对方告知，未核实；fulda 5090，14:18–14:29；本副本 + b6 + 他们的 build_v3，方案 B + C3；数据在 openmm-ES `experiments/2026-11-27_gpu_spline/out_c3/`）

- 每次 checkpoint：从正式作业 50 ns 的 checkpoint（测试拷贝）续跑，G0 / G1 / G2 = 4.7 / 5.0 / 4.7 ms。对比：G2 只有 C2 时 69 ms，0.8.20 时 238 ms。
- G2 跑到 50 ns 时每个边界：等 Sidecar 1.07 ms、换表 0.36 ms、读数 2.1 ms。折合每步约 228 µs；只有 C2 时约 236，0.8.20 时约 357。
- 从头跑 20 万步的稳态：G0 / G1 / G2 = 221 / 221 / 226 µs/步，和不加 C3 一样。
- 181 上的全栈验收（只比续跑对续跑）逐字节相同；全量回归还在跑。
