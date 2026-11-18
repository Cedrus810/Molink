# MOLINK 交接与续作执行计划 v0.1

> **已封存(2026-11-16,用户"你直接锁上 再也不读")。不读、不当现状;见 `docs/archive/README.md`。**

> **2026-10-25。写者:ZCode(规划/已做基线);执行者:下一位开发者。**
> **执行进度(2026-10-25 晚):T1–T6、T8 已完成;T7(GPU 节点)待条件;新增发现见 env/locks.md
> 事实卡与 docs/BASELINE_AUDIT.md CPU 表。剩余:GPU 节点任务包(T7)+ README 中标 ⏸ 的项。**
> 本文 = 当前状态快照 + 已踩平的坑(实测接口事实)+ 按序任务卡。
> 上游文档:`MOLINK_ARCHITECTURE_DESIGN_v0.1.md`(ARCH)、`MOLINK_CONSTRUCTION_PLAN_v0.1.md`(CP)、`README.md` 状态表、`env/locks.md` 版本锁定表。

---

## 0. 纪律(先读,违者回滚)

1. **不做任何 git 操作**,除非用户当次明确允许(全局规矩,最高优先级)。
2. **不装/不删/不升级任何包**,不动 `openmm_dev` 之外的 mamba 环境,不动 PBS;远端仓库操作一律 /tmp 克隆。
3. **本节点(无 GPU 登录节点)的 CPU 数字只用于 harness 验证,不进 G0 判定**(G0 必须 GPU timeline)。
4. 改 OpenMM 源码 = Phase 3(Tier 1),前置 G3;现在只读不写。
5. 用户喊停 = 全停。

---

## 1. 当前状态快照(2026-10-25 17:30 左右)

### ✅ 已完成并验证(44/44 单测全绿,`PYTHONPATH=. python -m unittest discover -s tests`)

| 交付物 | 验证方式 |
|---|---|
| Python 工具链:manifest 校验(ARCH §5+§5.1)/ Scheduling IR / legality v0 / scheduler v0 / cache / CLI | 40 个单测 + `demos/demo.sh`(含负向测试) |
| C ABI 通路:`build/libmolink_tool_s_cpu.so`(gcc 14.3 编译,8 符号) | `tests/test_abi_ctypes.py`:ctypes 驱动,能量 rel <1e-12、力 <1e-6 对照 numpy oracle;3 个负向测试 |
| CUDA 模块:`build/libmolink_tool_s_cuda.so`(nvcc 12.9,fatbin sm_86+sm_89,符号导出) | 仅编译级验证;**数值验证待 GPU 节点**;⚠️ 运行时 libcudart 解析到 12.4,见 locks.md |
| workload 生成:`bench/workloads/water_1k/`(1020 原子,固定种子) | 实际生成成功 |
| 变体 M:Reference 平台 22.2 steps/s;CPU 平台 534 steps/s | `runs/*/result.json` 带环境指纹 |
| 变体 A:openmm-torch 1.5 `TorchForce` + Reference,21.2 steps/s(同平台 M=22.2) | 实测跑通 100 步 |
| 随机 MACE 模型:`bench/models/mace_random_small.model`(2 层×32 通道,sm_86 上大概率的算力形状;float64;H/O 两种元素) | 交互式自测通过:forward+VJP 输出 E 与 (3,3) forces |

### 🔧 半成品(中断点,精确到文件)

1. **`bench/models/build_random_mace.py`**:自测段刚替换成已验证的交互式代码,**替换后未整跑过一次**。执行者先跑一遍确认(任务 T1)。
2. **`bench/workloads/generate.py`**:已加 `topology.pdb` 输出(openmmml 需要),**但 water_1k 未重新生成**——现有目录里没有 topology.pdb(任务 T2)。
3. **`bench/run.py`**:变体 **A2(MM+MLP)** 未添加,设计要点在任务 T3。
4. `bench/models/build_harmonic_model.py`、`bench/run.py` 变体 A:**完成**(上面 ✅)。

### ⏸ 未动(等条件)

- 变体 B(CUDA Graphs 是核心,必须 GPU)、C/D/E(依赖 Phase 1 插件/2/3)
- OpenMM 插件 `adapters/openmm_plugin/`(SKELETON,需 OpenMM 开发头文件机器)
- `bench/analyze.py`(nsys sqlite 解析,待真报告校准)
- CUDA 数值验证、G0 数据采集(必须 GPU 节点)

---

## 2. 实测接口事实卡(执行者直接用,别再踩)

### 环境 `openmm_dev`(mamba,`/home/ruigengji/miniforge3/envs/openmm_dev`)

- **openmm 8.5.2**:仅 Reference/CPU 平台(无 CUDA 平台构建)。
- **openmm-torch 1.5**:`import openmmtorch`(**包名无下划线**)。只导出 `TorchForce`(`PythonTorchForce` 是更新版才有)。模型是 TorchScript 文件;**`forward(positions)` 单参数**(传 `(pos, box)` 会崩 missing value for 'box');box 仅在 `setUsesPeriodicBoundaryConditions(True)` 时传。Reference kernel 可用;`libOpenMMTorchCUDA.so` 在 `lib/plugins/` 待 GPU。
- **torch 2.12.0**:CPU 模式本节点可用;**`torch.load` 默认 `weights_only=True`**——加载自有 pickle 模型要显式 `weights_only=False`(自有可信文件才允许);mace 构造时加载自身 constants.pt 需先 `torch.serialization.add_safe_globals([slice])`。
- **mace-torch 0.3.16**:`from mace.modules import MACE, RealAgnosticResidualInteractionBlock`(interaction 类在顶层,无独立 first 类;`interaction_cls` 与 `interaction_cls_first` 传同一个)。`mace.data.Configuration(atomic_numbers, positions, properties, property_weights)`;`AtomicData.from_config(...).to_dict()` **缺 `batch`/`head`/`ptr` 键且是 float32**(要补 zeros/`[0,N]` 并转 float64)。`mace.data` 无 `get_data_loader`。
- **openmmml 1.6**:`from openmmml import MLPotential`;`MLPotential('mace', modelPath=...)` 走 `torch.load`(同样受 weights_only 影响,见 T3);内部用 **OpenMM 8.5 `PythonForce`**(Python 回调路径,非 openmm-torch);混合负载入口 `createMixedSystem(topology, system, atoms, forceGroup=..., ...)`(需要 topology——这就是 T2 生成 topology.pdb 的原因)。
- gcc 14.3 / nvcc 12.9(conda-forge,env 内);无 nsys、无 nvidia-smi(节点属性)。
- 其他可用包(未用,备用):`openmmml` 的 anipotential/nequippotential/deepmdpotential 等、`openmmforcefields`、`openmmtools`、`mace-torch`。

### MACE 随机构造参数(已验证能建能算)

`r_max=6.0 Å, num_bessel=8, max_ell=2, num_interactions=2, hidden_irreps="32x0e+32x1o", MLP_irreps="16x0e", num_elements=2, atomic_numbers=[1,8], correlation=2, float64, seed=20261025`。随机权重只做**性能负载**(算力形状+autograd 路径真实),物理验证永远走解析锚点(harmonic / 锚点 2)。

---

## 3. 任务卡(按序执行;每卡独立可交付,带验收命令)

### T1 — 确认 MACE 构建脚本(2 分钟)

```bash
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python bench/models/build_random_mace.py
```
验收:打印 `self-test: E=... forces shape (3,3), grad path OK`。若 mace 内部 API 再漂移,按第 2 节事实卡对照修。

### T2 — 重新生成 workload(含 topology.pdb)

```bash
.../python bench/workloads/generate.py --preset water_1k --out bench/workloads/water_1k
ls bench/workloads/water_1k/   # 应含 system.xml state.xml topology.pdb meta.json
```
注意:water_10k/water_100k 的 preset 已在脚本里,生成即可(CPU 生成 100k 会慢,PME 建议忍一次)。

### T3 — run.py 加变体 A2:MM+MLP(openmmml+MACE,PythonForce 路径)

实现要点(全部实测依据在第 2 节):
1. runner 签名与现有 M/A 一致;`RUNNERS["A2"]`。
2. 加载模型前 patch `torch.load` 默认 `weights_only=False`(注释注明:仅加载本仓 `bench/models/` 自有文件;或用 `add_safe_globals` 白名单 mace 类)。
3. `PDBFile(os.path.join(workload, "topology.pdb"))` 取 topology;system 从 harness 传入;ML 区取**前 30 个原子**(`atoms=range(30)`,约 10 个水):真实 MM+MLP 混合形状,不是全 ML。
4. `potential = MLPotential('mace', modelPath=<model>); potential.createMixedSystem(top, system, atoms=range(30), forceGroup=1)`。
5. 变体名注册进 argparse choices 自动生效;`result.json` 里 `variant="A2"`。
验收:`MOLINK_PLATFORM=Reference ... bench/run.py --workload bench/workloads/water_1k --variant A2 --steps 20 --chunk 5` 跑通并落盘(20 步足够:目的是通路+每步成本量级,不是性能结论)。
预期坑:openmmml `createMixedSystem` 对 constraints 的处理(HBonds 约束在 ML 原子上可能冲突,报错就 `removeConstraints` 参数或换 atoms 区间避开氢);MACE r_max=6Å 与 2.17nm 盒的 PBC(信 openmmml 的 pbc 处理,崩了把 r_max 降到 5)。

### T4 — A2 对照记录

A2 与 M 同平台短程各一次,数字进 `runs/`,并在 `docs/BASELINE_AUDIT.md` 矩阵表补一行(CPU 列,标注"仅 harness 验证")。**不写任何 G0 结论**。

### T5 — 锚点 2:descriptor MLP 金标准(Phase 2 前置,纯 CPU)

新建 `sdk/examples/mlp_anchor/`:
- `reference.py`:小型定形 MLP(建议:输入每原子 [r_i 到固定参考点距离 或 简单 pair 特征 8 维] → 2 层隐藏 32(tanh)→ 每原子能量标量;E=ΣE_i,F=-∇E 用 torch autograd 求后转 numpy)。
- **必须含有限差分自测**(对照 `sdk/examples/tool_s/reference.py` 的写法,容差 ~1e-5 相对)。
- `tests/test_mlp_anchor.py`:随机构型上 autograd 力 vs FD 力。
这是后续 native 手写 VJP(C/D 消融)的对照物,形状刻意小(几百原子内每步 <10ms CPU)。

### T6 — AOTInductor 依赖实证(ARCH §7 术语区分的实证,半 天)

1. 用锚点 2 或 harmonic 模型 `torch.compile(backend="aot_inductor")` 导出 `.so`(CPU 版即可验证论断)。
2. `ldd` 导出产物 + 写最小 C 加载程序。
3. 结论写入 `docs/AOT_DEPENDENCY_AUDIT.md`:进程无 Python ≠ 无 LibTorch 的**实测依赖表**(哪些 .so、多大、加载路径)。

### T7 — GPU 节点任务包(上卡那天照单执行)

前置:`env/locks.md` 补 GPU 机器行;`export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:...`(否则 libcudart 落到 12.4,已记录风险)。
1. `tool_s_cuda.so` 数值验证:扩展 `tests/test_abi_ctypes.py` 增加 CUDA 分支(有 GPU 才跑,双精度对照 oracle,容差同 CPU)。
2. 变体 M/A 的 CUDA 平台版:需要带 CUDA 平台的 openmm(现有 8.5.2 无;查 `openmm_dev_861_12.9`/`openmm_8.6_dev` 环境是否就是——**先问用户,别自作主张切环境**)。
3. 变体 B(A + torch CUDA Graphs;同版本对照,排除免费收益)。
4. `nsys profile` 采 M/A/B × 三规模 → `bench/analyze.py` 校准查询 → 瓶颈排行榜 → **G0 判定**(标准:≥2 个组合中 ≥15% step 时间归因于模块边界;写死在 CP §3)。
5. A2 若在 GPU 跑,`MOLINK_PLATFORM=CUDA` + mace 模型 `.to('cuda')`(openmmml 自动处理 device,验证即可)。

### T8 — OPENMM_HOOK_MAP.md(读源码,每周 ≤20% 时间,Phase 3 预研)

读 openmm 8.5.2(`ReferenceCalcTorchForceKernel::execute`、`CudaCalcTorchForceKernel`、force 顺序、force 合并、`ContextImpl` 执行序),产出 `docs/OPENMM_HOOK_MAP.md`:哪里能插 event、哪里有隐式同步、哪些接口是 Tier 1 patch 的最小切面。**只读不写。**

---

## 4. 里程碑对齐(与 CP §1)

T1–T4 收尾 = **Phase 0 的 CPU 侧完备**(G0 数据仍缺 GPU 部分);T5–T6 = Phase 1/2 的金标准与实证储备;T7 = G0 判定 + Phase 0 出口;T8 = Phase 3 预研。G1 出口(CP §4)还差:插件在 OpenMM 机器编译、`molink_module_validate` 实现(ABI 已留 TODO 桩)。

## 5. 交接签收

- 仓库状态:`/home/ruigengji/molink`,未 git init(等用户允许)。
- 复验命令:`PYTHONPATH=. .../openmm_dev/bin/python -m unittest discover -s tests`(应 44 OK);`bash demos/demo.sh`。
- 所有 runs 数据在 `runs/`,锁定表在 `env/locks.md`,接口事实在本文第 2 节(与 locks.md 互为备份)。
