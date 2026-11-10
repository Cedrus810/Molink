# OpenMM-Kokkos 施工计划(CONSTRUCTION PLAN)

> **文档性质**:可执行施工计划,配套 [技术设计文档](OpenMM_Kokkos_Hybrid_Execution_Plan.md)(下称"设计文档")。设计文档定方向与验收原则,本文件定"在哪台机器、用什么版本、按什么顺序、写哪些文件、怎么验收"。
> **版本**:v1.0 · 2026-10-26
> **施工范围**:P0(互操作验证)与 P1(最小插件)细化到施工卡;P2–P5 只立里程碑门,不提前细化。

---

## 0. 锁定环境清单(Build Manifest)

以下为 2026-10-26 实地勘察结果,施工期间以此为冻结基线;任何一项要变,先改本表并注明原因与日期。

### 0.1 节点分工

| 节点 | 硬件 | 角色 |
|---|---|---|
| 本登录节点(无 GPU) | — | **主战场**:写代码、cmake 配置与编译、Kokkos Serial/OpenMP 验证、Reference 平台对拍、文档 |
| `kasuga01` | RTX 2080 Ti(sm_75 / Turing 11GB,驱动 580 / CUDA 12.9)+ 双路 Xeon Gold 6138 | GPU 实验节点 ①(慢卡对照) |
| `fulda` | RTX 5090(sm_120 / Blackwell)+ Core Ultra 9 285K | GPU 实验节点 ②(快卡主力) |

home 目录为共享盘,登录节点编译好的二进制在 GPU 节点直接运行;GPU 节点**只执行,不安装、不编译**。

### 0.2 软件环境(唯一环境:`openmm_dev`)

| 项 | 版本 | 备注 |
|---|---|---|
| 环境前缀 `OPENMM_DIR` | `/home/ruigengji/miniforge3/envs/openmm_dev` | 源码构建装进 env(egg-info),非纯 conda 包 |
| OpenMM | **8.5.2.dev-36a30cb**(git revision `36a30cbca54e727b216b606f3c011b67201eb8b4`) | 与设计文档写的 8.6.1 不同,已拍板改用现装版,见 §7 差异记录 |
| CUDA toolkit | 12.9(nvcc 12.9.86 + NVRTC 12.9.86,均随 env) | `openmm_dev/bin/nvcc`;链接 CUDA driver 用 env 内 stubs,见 §2 P0-0 |
| 主机编译器 | GCC 14.3(env 内 `x86_64-conda-linux-gnu-g++`;系统 `/usr/bin/c++` 亦可用,OpenMM-Het 用的就是系统 c++) | CUDA 12.9 支持 GCC ≤ 14,组合成立 |
| CMake | 4.4.3(`/usr/bin/cmake`),ninja 在 `~/binary/ninja` | OpenMM-Het 构建已验证 |
| Python | 3.12.13(env 内,含 openmm/openmmtools/openmmforcefields) | 基准脚本与对拍用 |
| **Kokkos** | **5.2.2**(工作目录内现成 `kokkos-5.2.2.tar.gz`,1,817,335 字节) | P0-1 解压构建,装项目内前缀;构建前先核对版本号与 arch 旗标支持 |

GPU 节点进入方式沿用 OpenMM-Het 基准脚本的路数:共享盘直接跑,脚本自带"GPU 空闲检查"(查 `nvidia-smi --query-compute-apps`),不空闲则拒绝出有效数字。nsys 在 GPU 节点可用(OpenMM-Het 用其出过 timeline);若不在 PATH,P0-2 第一步定位。

### 0.3 环境激活口径

```bash
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev   # env 的 activate.d 引用未设变量,激活时不要带 -u
```

---

## 1. 硬约束(安全边界,先于一切施工卡)

1. **写权限仅限 `~/openmm_kokkos/` 内**。`openmm_dev` 及一切 conda 环境、`/usr/local/cuda*`、其他所有项目目录均为只读。
2. **`OpenMM-Het/`(含 `fork/openmm`)是其他项目,全目录只读**。本项目需要 OpenMM 源码级信息时,依据来源依次为:① `openmm_dev` 的头文件(`include/openmm/`、`include/openmm/cuda/` 齐全,已核实);② 装好的 `libOpenMMCUDA.so` 的符号与内嵌 kernel 源(`strings`/`nm`,OpenMM-Het 验证过的手法);③ GitHub 上游 8.5.2 对应 tag 的公开源码。**不读取、不引用、不复制 `OpenMM-Het/` 内任何文件到本项目**;其 STATUS.md 的踩坑结论只作为已获知的知识点(逐条列在 §3.4),不搬运代码。
3. **不做任何 git 操作**(2026-10-26 拍板:暂不用 git,只写文件;将来要用,先经当次批准)。
4. **不向任何 conda 环境安装/卸载任何包**。Kokkos 装到项目内前缀 `third_party/kokkos-install`。
5. GPU 节点只跑二进制与脚本,所有产出(结果、日志、报告)写回本项目目录。
6. 每张施工卡的验收标准是"证据在案",不是"看起来能跑":对拍输出、profiler 记录、报告文件落盘到 `docs/` 或 `results/`。

---

## 2. P0 施工卡(互操作验证,Go/No-Go)

P0 目标与判据完全按设计文档 §3/§4 执行;本节给出落地步骤。施工卡顺序即执行顺序,每卡完成、验收证据落盘后,才开下一卡。

### P0-0 脚手架与工具链 smoke

**目的**:项目骨架立起来,证明"对着 openmm_dev 的 OpenMM 头文件 + env 内 CUDA stubs 能配置、能链接、能出空插件",不写任何 Kokkos 代码。

**步骤**:

1. 建目录骨架(对齐设计文档 §7,首次只建 P0 用到的部分):

```text
~/openmm_kokkos/
├── CMakeLists.txt
├── src/                    # P1 起放插件源码;P0 放 interop 实验程序
├── tests/
├── benchmarks/systems/     # P0-2 自建基准体系
├── docs/                   # P0_interop_report.md 等报告
├── results/                # profiler 输出、基准原始数(manifest 式,不存大轨迹)
└── third_party/            # kokkos-src/ 与 kokkos-install/(P0-1)
```

2. 写最小 `CMakeLists.txt`(`cmake_minimum_required(3.16)`、C++17),OpenMM 定位沿用已被验证的链接法:

```cmake
set(OPENMM_DIR "$ENV{OPENMM_DIR}" CACHE PATH "openmm_dev prefix")
find_library(OPENMM_LIBRARY OpenMM      PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
# 链接期用 env 内 driver stubs 即可;真实 libcuda.so.1 由 GPU 节点驱动提供(登录节点缺它是预期)
find_library(CUDA_DRIVER_LIBRARY cuda
    PATHS ${OPENMM_DIR}/targets/x86_64-linux/lib/stubs ${OPENMM_DIR}/lib/stubs
          /usr/local/cuda/lib64/stubs /usr/lib64 /usr/lib NO_DEFAULT_PATH REQUIRED)
find_path(CUDA_INCLUDE_DIR cuda.h
    PATHS ${OPENMM_DIR}/targets/x86_64-linux/include ${OPENMM_DIR}/include NO_DEFAULT_PATH)
```

3. 写一个 `toolchain_smoke` 可执行文件:构造最小 `System`+`Context`(CUDA 平台在登录节点会因无驱动失败,属预期;smoke 分两段——登录节点验证 Reference 平台路径与链接干净,`ldd` 无意外缺库;CUDA 段只编译不运行,拷到 GPU 节点跑通)。

**验收**:① 登录节点 `cmake -S . -B build -DOPENMM_DIR=... && cmake --build build` 零错误;② Reference 平台 smoke 在登录节点通过;③ CUDA 平台 smoke 在 kasuga01 或 fulda 通过。证据:`results/P0-0/` 下构建日志与两节点运行输出。

**产出**:骨架 + 可复用 CMake 链接段 + 环境口径脚本 `env.sh`(§0.3 内容)。

### P0-1 Kokkos 5.2.2 解压、核对与构建

**目的**:项目内得到一个可用的 Kokkos 安装:Serial + OpenMP + CUDA 三后端,arch 覆盖 sm_75 与 sm_120。

**步骤**:

1. **先核对再解压**:`tar -tzf` 列表完整性;`sha256sum` 记入 manifest;从解出的 `CMakeLists.txt`/version 头确认版本确为 5.2.2。
2. **核对 arch 旗标名**:读 tarball 内的 `kokkos/cmake/KokkosArch.cmake`(或 5.x 对应文件),确认 Turing(sm_75)与 Blackwell(sm_120)的旗标名(候选形如 `Kokkos_ARCH_TURING75` / `Kokkos_ARCH_BLACKWELL120`,以 5.2.2 实际定义为准)。**若 5.2.2 不支持 sm_120:停卡上报**,按实际支持的 arch 调整组合(例如仅 sm_75 + 由 CUDA 前端自动 `compute_120` 兜底与否,当场定),不得静默跳过 fulda 验证。
3. 构建 **Serial+OpenMP** 实例(登录节点,宿主编译器用 env 的 g++ 或系统 c++,与 P0-0 一致):

```bash
cmake -S third_party/kokkos-5.2.2 -B third_party/kokkos-build-host \
  -DCMAKE_INSTALL_PREFIX=$PWD/third_party/kokkos-install-host \
  -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/kokkos-build-host -j && cmake --install third_party/kokkos-build-host
```

4. 构建 **CUDA** 实例(登录节点可编译,无需 GPU):用 Kokkos 自带 `nvcc_wrapper`(env nvcc 12.9 + GCC 14.3),`Kokkos_ENABLE_CUDA=ON`,arch 双开 sm_75+sm_120;同样装项目内前缀(`kokkos-install-cuda`)。Serial/OpenMP 与 CUDA 分开两个安装,避免登录节点日常编译被 CUDA 后端拖慢。

```bash
export PATH=$PWD/third_party/kokkos-5.2.2/bin:$PATH   # nvcc_wrapper
cmake -S third_party/kokkos-5.2.2 -B third_party/kokkos-build-cuda \
  -DCMAKE_CXX_COMPILER=nvcc_wrapper -DCMAKE_INSTALL_PREFIX=$PWD/third_party/kokkos-install-cuda \
  -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_<TURING75>=ON -DKokkos_ARCH_<BLACKWELL120>=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=...   # 具体旗标以步骤 2 核对结果为准
cmake --build third_party/kokkos-build-cuda -j && cmake --install third_party/kokkos-build-cuda
```

5. 写 `tests/kokkos_smoke`:fill + reduce + atomic_add 各一个,数值自校验。登录节点跑 Serial/OpenMP 版;CUDA 版拷 kasuga01、fulda 各跑一遍。

**验收**:① manifest(版本、sha256、cmake 配置、编译器、arch 旗标)落盘 `results/P0-1/manifest.md`;② 三后端 smoke 在对应节点全绿,两块卡都跑到;③ 编译期记录:Kokkos CUDA 实例全量编译时长(它决定后续迭代节奏,入档)。

### P0-2 原生 OpenMM 基线与 context/stream/buffer 生命周期勘察

**目的**:拿到"不改任何东西的 OpenMM"在两块卡上的基线数字;同时把设计文档 P0 要求的"CUDA Context、数组、stream、force buffer、reorder 真实生命周期"画出来。**这一步没有基线,后面一切对比都是空的。**

**步骤**:

1. **基准体系自建**(不复制 OpenMM-Het 的 PDB):用 env 内 openmmtools 测试体系 + openmmforcefields 力场,生成三档——数千原子(vacuum/小蛋白,测 launch 开销)、约 2 万原子、约 7 万原子(显式溶剂,测稳态)。体系构造脚本入 `benchmarks/systems/`,构造参数与力场版本写进 manifest,保证可复现。
2. **基准脚本**:CUDA 平台,single/mixed 两精度,预热后计稳态 µs/step 与 ns/day(积分步长注明),多轮重复取中位数与分布;先在空闲 GPU 上跑(沿用空闲检查逻辑,忙则 ABORT)。
3. **nsys timeline**:每个体系各采一段,统计每 step launch 数、kernel 时间分布、memcpy 次数与数据量、GPU idle。产出存 `results/P0-2/<host>/`。
4. **生命周期勘察**(纯读,不写):
   - `openmm_dev` 的 `CudaContext.h`/`CudaArray.h`/`CudaPlatform.h` 头文件:context 创建、current stream、数组分配/释放、reorder listener 挂点、force buffer 布局;
   - `nm -D`/`strings libOpenMMCUDA.so`:确认 driver API 符号(`cuCtxCreate*`、`cuStreamCreate` 等)与内嵌 kernel 源里的 force buffer 定点缩放(预期 2^32、SoA 三分量面,OpenMM-Het 已核实过 8.5.2 同源代码,但本项目**重新独立核实一遍**并存证);
   - GitHub 上游 8.5.2 tag 的 `CudaContext.cpp` 公开源码对照(仅读,不落库)。
   - 产出 `docs/openmm_cuda_lifecycle.md`:一张时序/生命周期图 + 表(对象 × 创建点 × 销毁点 × 跨 step 复用情况)。

**验收**:两块卡、三体系、两精度的基线表 + nsys 统计落盘;生命周期图评审通过(能回答:P0-3 要拿的设备指针分别由谁持有、何时会失效)。

### P0-3 Kokkos ↔ OpenMM 互操作最小实验(Go/No-Go 核心)

**目的**:回答设计文档 H1——Kokkos 能否在 OpenMM 的 CUDA context 里安全计算并直接读写 OpenMM 管理的设备缓冲区。

**步骤**:

1. **拿到 `CudaContext&` 的合法入口**:以 env 内 `CudaPlatform.h`/`CudaContext.h` 头文件为准确定公共访问路径(候选:平台层 context 获取函数、或经 `ContextImpl` 内部数据;具体签名在动手时核对,不凭记忆写代码)。同时确定 OpenMM 当前 stream 的获取方式。
2. **实验 A(数组借用)**:创建真实 `Context`(CUDA 平台)后,对 `CudaArray`(先自建临时数组,再升级到真实 posq 只读)做:
   - Kokkos unmanaged view 包装设备指针(不分配、不镜像、不释放);
   - `Kokkos::parallel_for` 写/读 + `atomic_add` 归约;
   - 读回校验数值;`compute-sanitizer`(memcheck + racecheck)过一遍。
3. **实验 B(初始化顺序矩阵)**:Kokkos 先初始化 vs OpenMM Context 先建立的两种顺序 × 各自销毁顺序,共 4 组;每组内用 `cuCtxGetCurrent`(driver API 直查)核对当前线程活跃 context 与 OpenMM 创建的是否一致,记录 Kokkos 是否切走了 context。多轮重复创建/销毁 Context(设计文档点名:重复创建、异常恢复)。
4. **实验 C(stream 语义)**:Kokkos 以 OpenMM 当前 stream 为执行流(external-stream 构造 API 以 5.2.2 头文件为准)与独立 stream 两组:同流顺序性、跨流 event 同步、`Kokkos::fence` 语义、以及"OpenMM 排队中的 kernel 与 Kokkos kernel 的完成顺序"。
5. **实验 D(成本量化)**:单 launch、`fence`、event record/wait、1MB 级 H2D/D2H 的成本各测(µs 级,统计中位数)——P3 调度器设计的输入数据。
6. 两块卡各跑完整 A–D;结果与 profiler 截图存 `results/P0-3/<host>/`。

**验收**:所有实验在 kasuga01 + fulda 双卡通过 compute-sanitizer;每个实验的原始输出与结论表落盘;发现任何异常(context 被切、隐式复制、同步失效)如实记录,不粉饰。

### P0-4 Go/No-Go 报告

**目的**:汇总 P0-0~P0-3,出结论。

**步骤**:写 `docs/P0_interop_report.md`,按设计文档 §3 的三档判据(GO / CONDITIONAL / NO-GO)给结论;CONDITIONAL 必须写明所需适配层/补丁/受限配置及其维护成本;NO-GO 则按设计文档转向"独立 Kokkos 算子库"路线,本计划 P1 及以后作废重排。报告附全部证据索引(`results/P0-*/`)。

**验收**:结论明确、判据逐条对上证据;**不以"能编译"为验收**。

---

## 3. P1 施工卡(最小插件:一个 Kokkos Force)

前置:P0 结论为 GO 或 CONDITIONAL(且适配成本已记录)。P1 目标按设计文档 §4-P1:新增一个 `Force`,其计算走 Kokkos,其余一切(PME、nonbonded、积分、约束)仍由 OpenMM 原生处理。

### P1-1 插件骨架与注册

文件:`src/KokkosForce.h`(用户 API:bond/restraint 列表 + 参数)、`src/KokkosForceImpl.h/.cpp`、`src/kernels/CudaCalcKokkosForceKernel.h/.cpp`、`src/register.cpp`(插件入口)。

要点(全部来自已核实的公开机制,实现时仍以 env 头文件为准):

- 插件入口签名**无参** `registerKernelFactories()`(PluginInitializer.h ABI;OpenMM-Het 在真机上踩过"带参即崩"的坑,本项目直接按 ABI 写);
- 为 **CUDA 平台注册新 Force 对应的 KernelFactory**(`Platform::registerKernelFactory` + `contextCreated`/`createKernel` 路径),不替换任何既有 kernel;
- `Platform::loadPluginsFromDirectory` 加载我们的 `libOpenMMKokkos.so`;提供 `KokkosForce` 的序列化(`serialize` 接口)保持 System 可复制。

**验收**:Python 端 `System.addForce(KokkosForce(...))` + CUDA `Context` 创建成功;空力列表时能量=0、力=0,不影响其他力;Reference 平台无实现时给出明确报错(或提供 Serial/OpenMP 实现,P1-3 一并做)。

### P1-2 首算子:positional restraint(首选)与 harmonic bond(备选)

选 **positional restraint** 打头:每原子一个参考位置 + k,无 PBC 分支问题、无 1-4 exception、无参数导数需求,互操作风险最小。kernel 主体一份 Kokkos 代码,三处编译:Serial/OpenMP(登录节点验证)、CUDA(插件内)。

**数据通路(零复制原则,按设计文档 §2.2)**:

- 坐标:读 `posq`(`float4`:xyz + 电荷位)与 mixed 精度下的 `posqCorrection`(双精度补偿,重建全精度坐标的约定按 env 头文件核实后再写);
- 力:写入 force buffer,遵守 **2^32 定点、SoA 三分量面**(`forceBuffers[atom] / [atom+PADDED] / [atom+2*PADDED]`)协议,Kokkos 侧 `Kokkos::atomic_add` 到对应整型 view——布局与缩放以 P0-2 勘察记录为准,不凭记忆;
- 能量:`includeEnergy` 路径经 `ForcePostComputation` 返回并入总能;
- 索引:`atomIndex[internalRow] = systemIndex` 方向(OpenMM 内部行 ↔ 用户原子),挂 `ComputeContext::addReorderListener` 在重排后刷新绑定;`copyParametersToContext` 处理参数更新;force group mask(`ContextImpl::getLastForceGroups()`)决定本评估是否计算;
- buffer 扩容/context 重建时 view 重新绑定(设计文档 §2.2 第 5 条)。

**验收**:见 P1-4 对拍矩阵。

### P1-3 登录节点开发环(无 GPU 也能日推)

- 插件的 Kokkos 算子主体与平台胶水分层:算子只依赖 Kokkos view 与参数,胶水负责从 `CudaContext` 借指针;
- 登录节点:同一算子以 Kokkos Serial/OpenMP 编译成独立测试,对拍 OpenMM **Reference 平台**(双精度 ground truth)——这是日常主循环,不占 GPU;
- GPU 节点:完整插件路径。CMake 一个开关切三目标(`kokkos_backend=Serial|OpenMP|Cuda`)。

### P1-4 对拍矩阵与验收

| 维度 | 取值 |
|---|---|
| 精度 | single / mixed / double(以后端支持为准,逐档声明) |
| 边界 | 真空 + 正交 PBC(+ 三斜 PBC 若 restraint 实现涉及) |
| 调用模式 | forces-only / energy-only / both |
| force group | restraint 单独成组、与他力混组、MTS 场景 |
| 状态扰动 | 中途改 k/参考位置、`context.reinitialize`、触发 atom reorder、checkpoint/restore |
| 对照 | Reference(双精度真值)/ 原生 CUDA(自建等价 CustomExternalForce 对照)/ Kokkos CUDA |

通过门槛沿用设计文档 §5:容差不是拍脑袋数,以 P0-2 基线里"原生 CUDA vs Reference"的正常差异定 per-mode tolerance,冻结后逐档断言。另加一条硬指标:**无每步隐式 host 往返**(nsys 确认 restraint 路径 0 次 D2H/H2D)。

**P1 总验收**:三方对拍全绿 + nsys 无隐式搬运 + 基准(P0-2 同体系)给出"挂/不挂插件"的 µs/step 对照,进 `docs/P1_report.md`。性能不设"必须更快"的要求(设计文档 §6.4:P1 先求正确零复制)。

### 3.5 从 OpenMM-Het 结论继承的知识点(只继承结论,不搬代码)

1. 插件入口 ABI 无参;后注册覆盖先注册。
2. force buffer:2^32 定点、SoA 三面;`static_cast<long long>` 截断。
3. `atomIndex[internalRow]=systemIndex`;reorder listener 在重排上传后即被调。
4. force group 必须按 `getLastForceGroups()` 快照,多实例互不清空。
5. mixed 精度 = posq + posqCorrection 两段重建;single/double 打包约定不同。
6. CMake 链接走 env 内 `targets/x86_64-linux/lib/stubs`;登录节点 `libcuda.so.1` 缺失是预期。
7. 多 GPU 时 `finishComputation` 可能在 worker 线程执行 → 作为回退条件记录(本项目单 GPU 优先,多 GPU 场景先声明不支持)。
8. **最重要的一条(负结论)**:CPU offload bonded 在 2080 Ti/5090 上均 0.95–0.99×,无净收益;OpenMM CUDA 内部已把 bonded 与 PME 并发。本项目 P4(CPU/GPU 异构)预期值按此调低,一切以实测为准;任何"我方 fusion vs 我方未 fusion"的自比较都不得宣称超过原生 OpenMM。

---

## 4. P2–P5 里程碑门(只立门,不细化)

| 阶段 | 入口条件 | 出口判据(设计文档对应节) |
|---|---|---|
| P2 算子扩展与对照 | P1 验收全绿 | §4-P2:至少一个算子组合有可重复的端到端潜在收益;无收益则止步于可移植性成果 |
| P3 调度/融合框架 | P2 有收益组合 | §4-P3:fusion 开启后目标场景端到端净收益超 run-to-run 噪声;调度器自身开销被量化 |
| P4 CPU/GPU 异构 | P3 完成,且预期收益证据充分 | §4-P4:给出可重现的"何时启用/禁用"规则;默认关闭 |
| P5 工程化路线决策 | P2/P3 结论齐 | §4-P5:在 A(插件)/B(fork)/C(新平台)三路线中按证据决策 |

P2 起每阶段开工前,先按当期实测补细化施工卡(本文件升版),不预先展开。

---

## 5. 风险与回退

| 风险 | 概率/影响 | 识别点 | 回退 |
|---|---|---|---|
| Kokkos 5.2.2 不支持 sm_120(5090 跑不了 CUDA 后端) | 中 / 高 | **P0-1 步骤 2 强制闸门** | 调整 arch 组合上报;或 CUDA 后端仅在 2080 Ti 验证、5090 仅跑原生基线,报告降级为 CONDITIONAL |
| OpenMM CUcontext 与 Kokkos runtime 不兼容(P0-3 实验失败) | 未知 / 极高 | P0-3 A/B/C | 按设计文档 §3:受控适配层 → CONDITIONAL;不行 → NO-GO 转独立算子库路线 |
| 8.5.2.dev 基线与设计文档 8.6.1 有 API 差异 | 低 / 中 | P0-0/P1-1 编译期 | 差异点记录进 §7;升级门见 §7 |
| 定点力累积/索引方向凭记忆写错 | 中 / 高 | P1-4 对拍 | 一律以 P0-2 勘察记录为准;对拍矩阵逐档拦 |
| Kokkos CUDA 全量编译拖慢迭代 | 高 / 低 | P0-1 记录编译时长 | Serial/OpenMP 双前缀日常开发(已按此设计);CUDA 仅上节点前编 |
| 范围膨胀成"重写 OpenMM" | 中 / 极高 | 每卡验收时对照设计文档非目标清单 | 停卡、复核、上报 |
| GPU 节点被占导致无效基准 | 高 / 低 | 基准脚本空闲闸门 | 改期重跑;FORCE=1 的数字一律标记无效 |

---

## 6. 任务卡 backlog(与设计文档 §9 对齐)

| 卡号 | 设计文档对应 | 内容 | 施工卡 |
|---|---|---|---|
| T-001 | #001 | 版本冻结 manifest(openmm_dev 实况 + Kokkos 5.2.2 sha256) | P0-0/P0-1 |
| T-002 | #002 | OpenMM CUDA context/stream/buffer 生命周期图 | P0-2 |
| T-003 | #003 | external stream + unmanaged view 原型(实验 A/C) | P0-3 |
| T-004 | #004 | sanitizer/nsys 互操作验证(实验 A–D) | P0-3 |
| T-005 | #005 | Go/No-Go 报告 | P0-4 |
| T-006 | #006 | Force/ForceImpl/KernelFactory 插件骨架 | P1-1 |
| T-007 | #007 | positional restraint Kokkos 算子(三后端) | P1-2/P1-3 |
| T-008 | #008 | 定点力累积 + energy buffer 对接 | P1-2 |
| T-009 | #009 | 对拍矩阵(精度×PBC×group×状态扰动) | P1-4 |
| T-010 | #010 | 插件 on/off 基准对照 | P1-4 |
| T-011~#015 | #011–#015 | P2 阶段:算子扩展、native vs Kokkos vs fused、双卡、HIP smoke | P2 细化时开卡 |
| T-016~#020 | #016–#020 | P3 阶段:buffer 协议、fusion pass、stream/event 正确性、调度、fork 决策 | P3 细化时开卡 |

---

## 7. 与设计文档的差异与决定记录

| # | 设计文档原文 | 实际施工口径 | 决定来源与日期 |
|---|---|---|---|
| 1 | 基线 OpenMM 8.6.1 | **openmm_dev 现装 8.5.2.dev-36a30cb**;8.6.1 升级作为 P1 结束后的可选项(届时评估 API diff 与重建成本,单独开卡) | 用户拍板 2026-10-26 |
| 2 | Kokkos 版本 P0 阶段选定并锁定 | 锁 **5.2.2**(用户已放置 `kokkos-5.2.2.tar.gz` 于项目目录) | 用户提供 tarball,2026-10-26 |
| 3 | (仓库建议结构含 git 语义) | 暂不用 git,纯文件;启用版本控制前须当次批准 | 用户拍板 2026-10-26 |
| 4 | 设计文档 §11 引用上游源码 | 源码级依据补充两条本地路径:openmm_dev 头文件与 `libOpenMMCUDA.so` 符号;`OpenMM-Het/fork/openmm` 属其他项目,**排除在依据来源之外** | 用户指明 2026-10-26 |
| 5 | 设计文档 §4-P4 将 CPU bonded 列为可切换实验路径 | 预期值下调:同思路的前置项目已实测 0.95–0.99× 负收益;P4 仅在出现新的低成本驻留/重叠证据时开 | 勘察记录 §3.5-8 |

---

## 8. 立即执行的第一周序列(建议)

1. **P0-0** 半天:骨架 + smoke 三段(登录节点 Reference / 两 GPU 节点 CUDA)。
2. **P0-1** 一天:tarball 核对 → 三后端构建 → 双卡 smoke;重点盯 sm_120 闸门。
3. **P0-2** 一至一天半:三体系自建、双卡基线 + nsys、生命周期图。
4. **P0-3** 一至两天:实验 A→D 顺序推进,每实验先 kasuga01 后 fulda。
5. **P0-4** 半天:报告 + 结论,决定 P1 是否开工。

每卡完成后:验收证据落盘 → 更新本文件的任务卡状态 → (无 git,故)在 `docs/CHANGELOG.md` 追加一行"日期 + 卡号 + 结论"。
