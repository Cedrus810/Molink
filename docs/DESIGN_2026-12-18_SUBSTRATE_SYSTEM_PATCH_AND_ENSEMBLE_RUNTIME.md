# System 拓扑补丁、多副本联合恢复与构建/诊断治理设计稿

> **状态：F1–F5 已实施（2026-12-22）**，结果、用法、与本稿不同的地方见 `experiments/2026-12-22_substrate/RESULTS.md`。H-DEX 还没接 F3。
>
> 原状态：补齐 MOLINK 作为统一底座在 **System 改写、多副本集群级恢复、显存协同、构建与诊断治理** 四个方面的结构性空白，承接后续 **H-DEX、ML/MM、cuPotential 替换 `NonbondedForce` 以及多机（host-a / 180 / host-b）部署**。

## 必读

| 文件 | 为什么读 |
|---|---|
| `molink/forces/__init__.py` | 当前 `attach()` 仅支持追加 Force，不处理对既有 System 的删改与替换 |
| `molink/runtime/resume_files.py`、`molink/runtime/segment.py` | 现行单作业原子 checkpoint、SHA256 与步号校验（P0.1/P0.2） |
| `molink/runtime/multiwalker.py` | 现行多 walker 协调骨架 |
| `projects/hdex/README.md` | H-DEX 副本交换与 Cross-PME 的底座需求背景 |
| `docs/INDEX.md` §6.1 | NVIDIA `cuPotential` 替换 `NonbondedForce` 的立项记录 |
| `docs/STATE.md` §0、§5 | 多机构建与环境痛点（AVX-512、NFS 缓存、多套构建目录、cueq 环境变量） |

---

## 1. 要解决的问题

1. **只能“追加”不能“安全改写” `openmm.System`**：
   - `molink.forces.attach()` 只做 `system.addForce(f)`。一旦进入 ML/MM 嵌入（屏蔽 ML 区内部 MM 键与非键）、H-DEX（通道分解与多套 $\lambda$ 态）、cuPotential（替换整个 `NonbondedForce`），各上层项目只能各自直接改 `System`，极易出现重复计力、exception 冲突或力组号覆盖，且无法被 HamiltonianIR 审计。
2. **多副本/多 Walker 缺少跨副本原子 Checkpoint**：
   - P0.1/P0.2 解决了单作业的原子恢复，但对 H-DEX / REMD / 多 Walker 作业，若在一次交换或同步边界落盘中途崩溃，部分副本写了步 $t$、部分停在 $t - \Delta t$，重启后会静默产生状态撕裂。
3. **多运行时同卡显存无协调**：
   - 同一进程或同卡内同时运行 OpenMM CUDA、PJRT/XLA（`jax_mlp`）、cuEquivariance 与 KERNELCRAFT 时，各自按默认策略申请显存，容易在多模型或多副本场景下无预警 OOM。
4. **跨机构建与运行期排查成本高**：
   - 目前插件与模块构建分散在 `projects/openmm-kokkos/build/df-*`、`build/kernelcraft-abi16`、`build/jax_mlp-*`；host-a 系统 `g++` 编出的二进制带 AVX-512 在 host-b 上直接崩溃；缺少 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4` 会导致首次启动慢 5–6 倍；每次看并发重叠率都要手工挂 `nsys`。

---

## 2. 边界与不做

- **做**：
  - 声明式 `SystemPatch` 原语与审计记录（接 HamiltonianIR）；
  - 多副本两阶段联合原子 Checkpoint 与恢复校验（复用 `resume_files.py`）；
  - 统一 GPU 显存预算配置与启动前检查；
  - `molink doctor` 环境/二进制自检、统一构建清单 `build_manifest.json`、以及 `MOLINKForce` 内置轻量 CUDA event 计时探针。
- **不做**：
  - 不改变生产 conda 环境（只读使用 `openmm_dev` 等生产环境，不装卸包）；
  - 不在 MOLINK 里实现具体采样/交换算法（如 H-DEX 的 Metropolis 准则或 openmm-ES 的多 walker 偏置更新逻辑），只提供底层的状态提交、恢复与补丁原语。

---

## 3. 设计

### 3.1 声明式 System 拓扑补丁（`molink.system_patch`）

将对 `openmm.System` 的改写抽象为可序列化、可审计的声明式补丁列表，由 `apply_patches(system, patches) -> SystemPatchRecord` 统一执行：

| 操作类型 | 参数 | 语义与安全约束 |
|---|---|---|
| `mask_region_bonded` | `atoms: list[int]`, `force_types: ["HarmonicBond", "HarmonicAngle", "PeriodicTorsion"]`, `mode: "internal" \| "touching"` | 将完全落在 `atoms` 内（或接触 `atoms`）的经典键项移出/置零，记录被移除项数量与索引；**禁止静默跳过未知力类型** |
| `add_nonbonded_exclusions` | `atoms: list[int]`, `scope: "internal"` | 为 ML 区内部原子对注入 `NonbondedForce` exception（chargeProd=0, epsilon=0）；若已有冲突 exception 则显式报错或按 `on_conflict` 策略处理 |
| `replace_force` | `target_type: "NonbondedForce"`, `replacement: <force_provider>`, `preserve_group: true` | 校验目标 Force 唯一性，摘除原 Force 并换入替代模块（如 `cuPotential`），保留原力组或按指定组号分配 |
| `assign_force_groups` | `mapping: {component_id: int}` | 统一分配 0–31 力组，冲突即报错，防止不同模块覆盖同一力组 |

- **审计与 HamiltonianIR 联动**：
  - `apply_patches` 产出 `SystemPatchRecord`（JSON，写入作业运行目录 `system_patch.json` 并纳入续跑 `identity.json`）；
  - HamiltonianIR 依据 `SystemPatchRecord` + 模块 manifest 核对物理完备性（例如：`replace_force(NonbondedForce)` 时，替代模块必须在 H2 准入声明里标注 `role: "replacement"` 及覆盖的物理项，否则拒绝运行）。

---

### 3.2 多副本联合原子 Checkpoint（`molink.runtime.ensemble`）

面向 H-DEX、REMD、多 Walker 作业，在现有单副本 `resume_files.py` 之上增加一层**协调者两阶段提交协议**：

1. **阶段 1（准备）**：在同步/交换边界步 $S$，每个副本 $r \in \{0, \dots, R-1\}$ 先跑完本副本 `commit_checks`，再各自写出带步号的文件：
   - `replica_<r>/checkpoint_<S>.chk`
   - `replica_<r>/tables_<S>.npz`（若有本地表或方法状态）
   - 向协调者上报 `(replica_id, step=S, file_sizes, sha256s, replica_state)`。
2. **阶段 2（原子发布）**：仅当**全部 $R$ 个副本**均成功上报同一目标步 $S$ 且文件校验通过后，协调者写入临时文件并 `os.replace` 原子发布唯一的权威指针 `ensemble_state.json`：
   ```json
   {
     "molink_ensemble_state": 1,
     "step": 5000,
     "exchange_round": 50,
     "identity_sha256": "...",
     "global_state": { "replica_to_state": [2, 0, 3, 1] },
     "replicas": {
       "0": { "checkpoint": "replica_0/checkpoint_5000.chk", "size": 123456, "sha256": "..." },
       "1": { "checkpoint": "replica_1/checkpoint_5000.chk", "size": 123456, "sha256": "..." }
     }
   }
   ```
3. **续跑与故障恢复**：
   - 启动恢复时，先按 `ensemble_state.json` 校验全部 $R$ 个副本的 `identity`、文件大小、SHA256 与 OpenMM 步数；
   - **全部通过后**才切换恢复点并清理较新的未提交残留文件；任一副本缺失或损坏即立刻失败且保留磁盘原样（严格延续 P0.1/P0.2 原则）。

---

### 3.3 跨模块 GPU 显存预算策略（`molink.runtime.memory`）

- 在作业配置中提供可选 `gpu_memory` 块：
  ```yaml
  gpu_memory:
    mode: shared_budget      # default | shared_budget
    pjrt_fraction: 0.45      # 给 XLA/PJRT 的显存上限提示（需在加载 PJRT 前检查）
    kc_arena_max_mb: 256     # KERNELCRAFT scratch arena 上限
    min_free_mb: 1024        # 建 Context 前剩余显存红线
  ```
- 启动前读取当前设备剩余显存，若多副本/多模型预计总需求超过可用显存或未设置 PJRT 预分配抑制策略（如 `XLA_PYTHON_CLIENT_PREALLOCATE=false`），提前给出明确诊断或按配置拒绝启动，避免跑到中途才 OOM。

---

### 3.4 构建治理与内置诊断（`molink doctor` + 轻量计时探针）

#### A. 统一构建清单（`build/build_manifest.json`）
- 为 `MOLINKForce` 插件、`kc_module`、`jax_mlp`、`edge_builder` 等二进制产物提供统一的构建脚本入口与 `build_manifest.json`，记录：
  - `artifact_path`、`sha256`、`git_commit`、`abi_version`；
  - `host_isa`（如 `x86-64-v3` 无 AVX-512 vs `avx512`）、`cuda_archs`（`sm_75,sm_86,sm_89,sm_120`）；
  - `compiler`（标明是否 conda g++，防止 host-a 产物在 host-b 上 `SIGILL`）。

#### B. 命令行自检：`molink doctor`
零副作用、无需改环境的诊断工具，支持 `molink doctor [--compose spec.yaml] [--check-nfs]`：
1. **二进制与架构检查**：扫描配置引用的所有 `.so` 与 `.pjrt`，用 `readelf` / `cuobjdump`（若可用）检查是否含本机不支持的 CPU 指令集（如在非 AVX-512 机器上检出 AVX-512）以及是否包含当前 GPU 的 `sm_XX` cubin/ptx；
2. **ABI 与契约检查**：`dlopen` 核对 `molink_abi_version` 与可选符号；
3. **环境变量与本地盘检查**：检测到使用 `cuequivariance` 模型时，核对 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4` 是否已设置、以及 `preload_libs` 是否指向高延迟 NFS 而未走本地副本（如 host-b `<home>/molink_rt/`）；
4. **NFS 缓存一致性提示**：对 `--check-nfs` 可选执行 direct-read 校验（针对 `STATE.md` §0 记录的 `nocto` 读旧内容问题）。

#### C. `MOLINKForce` 内置轻量 CUDA Event 探针
- 新增可选开关 `MOLINKForce.setProfiling(bool)`（默认 `false`，关闭时零开销）：
  - 开启后复用每个模块已有的 CUDA event（或首尾各增一对带计时的 event），在每个段边界汇总并暴露 `getModuleTimings()`：每个模块的平均/P95 耗时、总 Force 耗时、以及并发重叠率（$\frac{\sum t_i}{t_{\text{total}}}$）；
  - `SegmentRunner` 可选在作业结束或 `report` 边界写出 `timings.json`，无需每次手挂 `nsys` 即可定位性能退化。

---

## 4. 验收标准

| # | 内容 | 判据 |
|---|---|---|
| E1 | `SystemPatch` 正确性与防重（CPU） | 对水盒/蛋白-配体体系应用 `mask_region_bonded` + `add_nonbonded_exclusions`：被屏蔽区内部 MM 能量归零、区外能量逐位不变；重复施加冲突补丁或力组冲突时明确报错 |
| E2 | `replace_force` 准入联动 | 替换 `NonbondedForce` 时，未声明 `role: "replacement"` 的模块被 HamiltonianIR 拦截；合法替代模块写入 `system_patch.json` 并通过恢复身份核对 |
| E3 | 多副本联合原子恢复 | 4 副本作业在步 200 落盘时注入第 3 副本写入失败：`ensemble_state.json` 仍指向上一完整步 100；撤掉注入续跑后，4 副本全部从步 100 一致恢复，最终轨迹与无中断运行对齐 |
| E4 | `molink doctor` 负向诊断 | 故意喂入（a）缺 `CUEQUIVARIANCE_OPS_U1D_ALGOS=4`、（b）缺当前 GPU `sm_XX`、（c）含 AVX-512 指令的 `.so` 模拟用例，均以非零码退出并给出可执行修复提示 |
| E5 | 轻量计时探针 | 关闭 `setProfiling(false)` 时 2080 Ti / 5090 每步耗时与基线无统计差异；开启后 `getModuleTimings()` 与 `nsys` 实测模块耗时误差在 5% 以内 |

---

## 5. 施工分步（建议）

1. **F1**：`molink doctor` + `build_manifest.json` 规范（投入小、立刻减少多机踩坑）。
2. **F2**：`MOLINKForce.setProfiling` 轻量 CUDA event 探针（为自动调度与日常调优提供零门槛观测）。
3. **F3**：`molink.runtime.ensemble` 多副本两阶段原子恢复（可直接服务 H-DEX 与多 Walker 作业）。
4. **F4**：`molink.system_patch` 声明式补丁与 HamiltonianIR 替换准入（为 ML/MM 与 `cuPotential` 替换 `NonbondedForce` 铺路）。
5. **F5**：`molink.runtime.memory` 多模块显存预算与启动前检查。

---

## 6. 待用户定

1. **构建矩阵统一脚本**：是否要把 `projects/openmm-kokkos`、`compiler/kernelcraft`、`sdk/modules/{jax_mlp,edge_builder}` 收拢到一个顶层 `scripts/build_all.sh`（默认按 `sm_75,86,89,120` + 无 AVX-512 通用口径编），同时保留旧目录不动？
2. **多副本恢复与 H-DEX 对接**：H-DEX 目前已做到 M0–M7（`projects/hdex/`），是否希望 F3 优先拿 H-DEX 的 4 副本交换作为第一个验收场景？
3. **`SystemPatch` 作用范围**：第一版是否先聚焦 `NonbondedForce` 替换（cuPotential）和区域内 `exclusion / bonded` 屏蔽（ML/MM），把更复杂的炼金术 Softcore $\lambda$ 插值继续留在 H-DEX 内部？
