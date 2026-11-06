# 通用 C ABI 装载器冒烟（2026-11-03，181 kasuga01，2080 Ti）

对应 `docs/ABI_MODULE_LOADER_DESIGN.md` §4 步 1–4。脚本 `run_loader.sh`，运行目录 `runs/20261103T153256/`，
构建 `projects/openmm-kokkos/build/ldr-20261103T153256/`，PID 579394（`pids.txt` 第二行），15:32 启动，15:36 结束，`exit=0`。无 shim，没跑 benchmark。

第一次运行（`runs/20261103T152948/`，PID 577137）在编译 SWIG 包装时失败，没有跑任何测试：OpenMM 的 `swig/typemaps.i`
用到 numpy C API 和 `isNumpyAvailable()`，后者在 OpenMM 自己的 Python 构建里定义、没有随 `swig/` 安装。
改法：`python/molinkforce.i` 里补定义（第一次用到时 `_import_array()`，没有 numpy 就退回普通序列），CMake 加 numpy 头文件目录（`openmm_dev` 里已有，没装任何东西）。

## 用户原话

- 2026-11-03："那么你先写 你的接口（ 然后再说测量的 事儿"
- 2026-11-03："A：SWIG 包装 做但是我怕慢。。。"；"是 这样的 torch 是因为反复 反复 cpu-gpu 传来传去  （ 闹心 ）所以 应该没问题"

## 结果

| 测试 | 结果 | 说明 |
|---|---|---|
| `test_abi_module_cuda`（新） | 53/53 | `abi_probe` 模块（用到 §2.3 全部六个标准缓冲区）经 `abi.module`，对照 Reference / CUDA `CustomExternalForce`（同名全局参数 s），3 精度 × 真空 / 三斜 PBC；s 默认值、`setParameter`、`updateParametersInContext`（每粒子参数重新上传）、500 步后（周期体系途中 reorder，模块拿未折回坐标 + `box` 做最小镜像）。另 4 条报错路径 |
| `smoke_molinkforce.py`（新，Python / SWIG） | 5/5 | Python 建 System 与 `MOLINKForce`，`system.addForce`、`setParameter`、`getParticleParameters`、`cast` / `isinstance`、C++ 异常变成 Python 异常 |
| `exp_abi_module_cuda`（openmm-ES φ/ψ 模块，新 create JSON） | 正常 | 结构行与上一次 0 行不同；见下 |
| 回归 7 个测试 | 全过 | 与 `experiments/2026-11-02_abi_module/runs/20261102T191917` 全文 0 行不同 |

**Python 路径与 C++ 路径给出同样的数**：Python 里跑 openmm-ES 的 φ/ψ 模块，对 Reference CTF 的误差
P0：|dE| 1.135e-3、max|dF| 1.408e-2；P1：1.440e-4、2.250e-2；与 C++ 实验程序本次和上一次的 P0 / P1 行逐字相同。

**openmm-ES 模块在新 create JSON 下照常工作**（它按键名找 `torsions` 与 `globals`，新 JSON 把前者放进 `config`、后者由 runtime 生成，名字一样）。
P0 / P1 两个时刻的数与 2026-11-02 运行逐字相同。"200 步后"的 single / mixed 两行与上次不同（double 那行相同）：那是 Langevin 动力学后的坐标，
没开 DeterministicForces；推测是 single / mixed 下力的累加顺序不定导致轨迹不同，**没有验证**。两次运行里模块与原生 CTF 的误差都同量级。

**判据的松紧**：力的判据有区分力（如 mixed 三斜 500 步后：模块 9.1e-4，原生 1.18e-3，tol 2.35e-3）。能量判据由一阶舍入上界 u·L·Σ|F| 主导，比实际误差大 3–4 个数量级（如 4.6e-2 vs 8.6e-6），只能抓大错。

## 未做 / 局限

- 没测每步时间（冒烟）；没跑 nsys；没测 CUDA Graphs；只在 2080 Ti。
- Python 包装只暴露了 `MOLINKForce` 的主要方法（见 `python/molinkforce.i`）；`setExecutionOrder`、任务声明等 M4 接口没包。
- XML 序列化（§2.6 B 的那一半）没做。
- openmm-ES 侧按设计稿 §3 的对齐改动由对方做；本次只验证了它现有的 `.so` 在新接口下仍可用。

## 补：create 失败原因 + openmm-ES 对齐后的模块（2026-11-03 16:21，`runs/20261103T162122/`，PID 674620，exit=0）

用户（对"约定可选符号 `molink_module_create_error()`"）："加一个嘛"。`abi.h` 不改。

- 装载器：`create` 失败时 `dlsym("molink_module_create_error")`，有就把原因附在报错后（`AbiToolSCuda.cpp`）。`abi_probe` 导出该符号。
- `LDR_PREV` = 上一节运行，`LDR_ESMOD` = openmm-ES 对齐后的模块 `openmm-ES/experiments/2026-11-03_molink_abi_align/libost_torsion_umbrella.so`（0.2.0）。
- `test_abi_module_cuda` 53/53，与上一节只差 1 处（成对的 2 行）：报错路径现在带原因 "…: per_particle must be [k, x0, y0, z0]"。
- `exp_abi_module_cuda`（换成 0.2.0 模块）：除模块路径行外 0 行不同；P0 / P1 与 double 各行的数与上一节逐字相同；single / mixed 的"200 步后"两行又变了（同上一节，未开 DeterministicForces 的 Langevin）。
- Python 冒烟 5/5（φ/ψ 用 0.2.0 模块，P0 / P1 数与上一节相同）；其余 7 个回归 0 行不同。

## 补：表格（§2.9；2026-11-03 17:47，`runs/20261103T174756/`，PID 717855，exit=0）

用户（对"先做路径 B 要用的 bias 表，可以吗？"）："可以"。

- 接口：`MOLINKForce::addTable(name, shape)` / `setTableValues` / `getTableValues` / `getTableShape`，仅 `abi.module`；`updateParametersInContext` 连表一起整体上传，下一次力评估生效；建 Context 后加表报错。create JSON 加键 `"tables"`（名字、形状、offset），标准缓冲区加 `tables`（device，double）。Python（SWIG）同样暴露。
- 对照：`CustomCVForce`（按 g 分组的 CEF 作 CV，`Discrete1DFunction` 表 w，改表走 `setFunctionParameters` + `updateParametersInContext`）。`CustomExternalForce` 不支持表，已查 OpenMM 头文件。
- `test_abi_module_cuda` 53 → 94/94：新增表格 3 精度 × 真空 / 三斜 × {w0，改表到 w1，500 步后}，全在判据内，力误差与原生 CVForce 同量级（如 mixed 三斜改表后：模块 6.98e-4、原生 6.60e-4、tol 1.33e-3）；中途改表（第 5 步后 w0 → w1）：模块与 Reference 差 2.28e-9 nm，原生 3.08e-9，晚一步改的对照 6.31e-4 nm；3 条新报错路径。旧的 53 行里只有 1 行变了，是报错信息里的构建目录名。
- Python 冒烟 6/6（新增表格 API 结构检查）；`exp_abi_module_cuda` 除"200 步后"single / mixed 两行（同前两节，未开 DeterministicForces）外 0 行不同；其余 7 个回归 0 行不同。
- 未做：表的每步开销、大表（如 300×300）的上传耗时没量。

## 补：XML 序列化 + Python 包装补全（2026-11-03 18:17，`runs/20261103T181727/`，PID 765462，exit=0）

用户（对"接下来做 XML 序列化，还是 Python 包装补全？"）："走起  然后 做完了之后 整体  看看  大概性能"。

- XML 序列化：`src/MOLINKForceProxy.cpp`（只进 API 库 `libOpenMMMOLINK`，装载时自动注册）。存后端、变体、模块库路径、实例配置、周期开关、force group、名字、执行顺序、每粒子参数名与值、全局参数、表。
- 新测试 `test_molink_serialization_cuda` 9/9：一个 System 里放 restraint + 全局参数、abi.module + 表 + 配置 + 名字、Tool S + 执行顺序三种 MOLINKForce；存 → 读 → 再存 XML 逐字相同（69709 字节）；字段全部一致；原 System 与读回的 System 各建 Context，三个 group 的力逐位相同、能量差 0。
- Python 包装补全：`setExecutionOrder` / `getExecutionOrder` / `resolveExecutionOrder`、静态 `getBackendParameterNames` / `getBackendGlobalSlots` / `getBackendTasks`。Python 冒烟 6 → 11/11（新增 [3]：Python 里 XML 存读，读回后力逐位相同；后端表查询；执行顺序）。
- 回归：`test_abi_module_cuda` 94/94 与上一节只差报错信息里的构建目录名；其余 7 个 0 行不同。
- 构建日志里 make 报"检测到时钟错误"（NFS 时间戳），测试用的是新代码（新测试存在且通过）。

## 补：CPU / Reference 平台宿主中转 + minimize 兜底（2026-11-04，§2.10）

用户（对"给 `abi.module` 加 CPU / Reference 实现，要我按这个做吗？"）："1 是的 但是 （ 好像em 通常都在 cpu上为主？ 是我记错了吗"；对"181 现在满载"："那么 你看181 现在空吗？  不空就试试"。

**原因（读 OpenMM 36a30cb 源码 + 本节对照实验确认）**：`CommonMinimizeKernel::lbfgs()` 在 GPU 能量 `!(fabs(E) < FLT_MAX)` 时调 `evaluateCpu()`，用同一个 System 另建 CPU（没有则 Reference）Context；只有 CUDA 实现的 MOLINKForce 在那里建不起来。

**做法**：`src/HostCalcMOLINKForceKernel.{h,cpp}`（CUDA 插件里，注册到 CPU 平台；Reference 上没有实现时也注册），只接 `abi.module`：坐标拷到 GPU → 同一模块 → 力拷回。

**运行**（都在 181，2080 Ti）：
- `runs/20261104T153501/`（PID 78882）：15:05 启动时 181 满载（load 77，别的窗口约十几个 python），激活环境就用了约半小时；中途我误以为它没起来又启动了一次（PID 95745），发现后按 PID 杀掉（`pids.txt` 有记录），留下的一个 cmake 配置进程自行结束。这次用两粒子重叠作 minimize 的 trigger，不合适（见下）。
- `runs/20261104T160316/`：trigger 改成常数 1e39 的 CEF，CUDA 编译报 "floating constant is out of range"（常数被编成 float 字面量）。
- `runs/20261104T161358/`（PID 158959，exit=0）：trigger 改成全局参数 `big` = 1e39。

**结果（`runs/20261104T161358/`）**：
- CPU / Reference 平台三方对照（模块 vs Reference CEF vs 同平台 CEF，真空 / 三斜 × 默认、setParameter、updateParametersInContext）：全过，如 CPU 真空力 1.6e-4（tol 4.6e-4）。
- minimize，trigger 打开：
  - 对照 `abi.tool_s` 报 "backend 'abi.tool_s' has no CPU implementation"，说明 minimize 确实另建了 CPU Context（**原因坐实**）；
  - 没有 trigger 时 `abi.tool_s` 正常 minimize（1.0156e6 → −103）；
  - `abi.module` 不再报错，minimize 正常返回（**原问题不再出现**）。
- 原判据"trigger 下能量下降"不成立：1e39 的常数让 double 看不见 1e23 以下的变化，L-BFGS 立即停；不带 MOLINKForce 的对照同样 1.0156e6 → 1.0156e6、不报错。判据已改为"不报错、行为与对照一致"（`tests/test_abi_module_cuda.cpp`）。新判据已跑过：见下。
- 两粒子重叠作 trigger 也不行：CPU 平台的 nonbonded 同样按 float 算，力约 2.5e46 溢出，OpenMM 自己报 "infinite or NaN"。那种体系本来就救不回来，与 MOLINK 无关。
- `kokkos.restraint`、`abi.tool_s` 在 CPU 兜底时仍报 "has no CPU implementation"（不在本次范围）。
- 回归：其余 9 个测试 0 行不同；`exp_abi_module_cuda` 0 行不同。

**没验证的**：性能脚本里 DHFR（openmmtools JAC）那次 minimize 报错，是否就是这条兜底路径触发的，没回去复跑。

**复跑（用户："可以"；`runs/20261104T163859/`，PID 193792，exit=0）**：改过判据的测试作为代码跑了一遍。`test_abi_module_cuda` 121/121，与上一次只差报错信息里的构建目录名和 minimize 那几行（判据改动本身）；其余 9 个测试全过、0 行不同。minimize：对照 abi.tool_s 报 "has no CPU implementation"，无 trigger 正常（1.0156e6 → −103），abi.module 在 trigger 下不报错、行为与不带 MOLINKForce 的对照一致。
