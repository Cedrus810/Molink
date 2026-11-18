# KERNELCRAFT V1-5:Memory planner(2026-11-15)

用户:"可以继续"(2026-11-15,对"下一步按计划是 V1-5(memory planner)。要我接着做吗?")。
计划 `docs/KERNELCRAFT_V1_PLAN_DRAFT.md` §4 V1-5(含 V0 遗留 U4 显存峰值实测)。只在 181 2080 Ti 上跑;fulda 未跑。

## 做了什么

- **`lowering/memory.py`**:
  - `plan_memory(plan, host_reads)`:在**实际发射表**(融合之后的 boot / step 表)上算每个父槽的存活区间(step、boot 两阶段),
    再贪心分配 arena 偏移(字节数从大到小;≥ 256 B 对齐 256,更小的对齐 16)。
  - `verify(plan, mplan, host_reads)`:R-02 arena 版独立复核。从发射表重算区间,任何地址重叠的父槽对必须区间不相交
    (或是合法合并的对换对),否则 KC-E002。执行器只运行复核通过的计划(`MemoryPlanError`,在任何 CUDA 调用之前)。
  - 区间规则(单 stream 全序,happens-before = 发射序,RFC §4.2 冲突 1):record 与额外拷回到 step 末;@t+1 状态到 step 末;
    @t 状态从 step 开始、用完即死;读到上一步值的非状态槽持续存活;从未被写的槽 = 静态数据,全程存活;
    槽对换对 (X@t, X@t+1) 两者区间取并集(每块内存隔步换角色),原区间不相交则合并为同一块(对换成空操作)。
- **IR 层 R-02 改为 liveness 版**(`analysis/verifier/rules.py`):`alias_policy="epochs_share_storage"` 的 buffer,
  其 epoch 实例区间相交才拒(同节点读旧写新也算相交,不允许原地覆盖);其他非空声明仍拒。新注入 NT-03b。
- **执行器**:`runtime/executor.run(memory_plan=True)` 一次 `cudaMalloc` arena,父槽 = 基址 + 偏移,视图跟父槽;
  trace 加 memory 段(分配字节、分配次数、合并对、cudaMemGetInfo 实测差)。C 侧加 `kc_mem_info`(ABI 9)。
  `session.run_spec(memory_plan=)`、`run_c0c3.py --plan-memory`(与 `--fuse --graph` 合用 = B5)。
- 体系构造 `cv_md_system`(md64 + k 个 CV)从 `tests/md/test_fused_identity.py` 挪到 `verification/systems.py`,三处测试共用。

## planner 在 md64 上的决定(两种发射计划都一样)

- 合并:`forces@t`+`forces@t+1`(forces@t 在 vv_v_half 用完,forces@t+1 在之后的 force_zero 才清零)、
  `velocities@t`+`velocities@t+1`(v@t 在 vv_v_half 用完,v@t+1 在 vv_v_half2 才写出)。
- 不合并:`positions@t`/`positions@t+1`(vv_x 同节点读旧写新;rmsd 观测在 positions@t+1 产生后仍读 positions@t)。
- 各算子 scratch(键、LJ、contact、动能)互相共址,并与已死的状态区共址;record 只与在它之前死掉的 buffer 共址。

## 正确性

| 检查 | 结果 |
|---|---|
| 身份变换 `tests/md/test_memory_identity.py`:md64 / md64+32cv × (B1, 融合) × (普通发射, graph),200 步,planned vs 逐槽分配 | record + 逐算子能量分量全部逐位相同;末态只有融合 32cv 差 5.3e-17(atomic 次序),其余逐位相同 |
| 复核负向 `tests/memory/test_memory_verify.py`(无 GPU):同时存活两槽共址、LJ scratch 盖在正在累加的 forces@t+1 上、positions 对换对非法合并、host 读的 record 被后续 scratch 覆盖、未对齐、缺偏移 | 全部报 KC-E002;执行器以 lib=None 调用也在分配前拒绝 |
| IR 层 R-02:forces / velocities 声明共用存储(c0、rmsd、contact) | 零误报;positions 声明 → KC-E002(NT-03b) |
| 全套 `pytest compiler/kernelcraft/tests`(181,`openmm_8.6_dev`) | 274 passed, 2 skipped |

容差 `tolerance/kernelcraft-v1/base.json` 0.3.0 `#planned_vs_unplanned_{record,state}`(tau 1e-9)。

## 显存(U4;`mem_measure.py`,每个配置单独进程,boot + 1 步;`memory_181.json`)

| N | 配置 | 请求字节 逐槽 → arena | 分配次数 | 实测 cudaMemGetInfo 差 逐槽 → arena |
|---|---|---|---|---|
| 10648 | C0 | 2.30 → 1.66 MB(−28 %) | 19 → 1 | 4 → 2 MiB |
| 10648 | K32 未融合 / 融合 | 2.31 → 1.66 MB | 99 / 27 → 1 | 4 → 2 MiB |
| 110592 | C0 | 23.9 → 17.3 MB(−28 %) | 19 → 1 | 34 → 18 MiB(−47 %) |
| 110592 | K32 未融合 / 融合 | 23.9 → 17.3 MB | 99 / 27 → 1 | 34 → 18 MiB |

- 实测降幅大于请求字节降幅:逐槽分配时每个大块各自按驱动页向上取整,arena 只取整一次。
- **N ≤ 4096(V1 测速用的规模)量不出差别**:总量 < 2 MiB,在 cudaMemGetInfo 的页粒度以下;同进程内后续分配还会复用已预留的页(同进程连测时多数读到 0)。所以实测只在单独进程、N ≥ 10648 上做。
- 融合与否几乎不改变字节数(CV 的 scratch 很小);节省主要来自两对状态合并(各 3N 个 double)与 LJ / 动能 scratch(各 N 个 double)共址。
  V1 体系里没有大的临时量,planner 的收益在这个规模上就是这些;邻居表、PME 网格等大临时量属 V2。

## 速度(冒烟,181,单次重复;`smoke_181/`)

B4(融合 + graph)→ B5(+ planner)p50:K0 N=1000 0.288 → 0.290、K32 N=1000 0.314 → 0.315、K0 N=4096 3.138 → 3.143、
K32 N=4096 3.169 → 3.171 ms(差 ≤ 0.7 %)。planner 只改地址,发射序与 kernel 不变,预期不改速度;正式对照归 V1-7 消融(B5)。

## 遗留

- fulda 5090:全套测试已在 V1-6 时跑过(287 passed / 2 skipped,含本批测试);显存实测未在 fulda 上做。
- 分配器是一次贪心(大到小、最低偏移),没有做最优性比较;V1 规模下 arena 主要由静态数据与不可合并的 positions 对决定。
- record 一律按"每步都被拷回"处理(record_every > 1 时偏保守)。
- 计划层工件:内存计划目前只在 trace 报告里记合并对与字节数,没有落成单独的 JSON 工件。
