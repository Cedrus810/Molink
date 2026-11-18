# KERNELCRAFT V1-3:融合接入执行器 + 身份变换 gate + 第一次融合测速(2026-11-14)

用户:"是的先顺着 V1-3 到 V1-7 还剩 5 批 这个往下做";测速"都跑"。计划 `docs/KERNELCRAFT_V1_PLAN_DRAFT.md` §4 V1-3。

## 做了什么

- 执行器:融合 op 码 `TPL_DIST_BATCH` / `TPL_CONTACT_BATCH` / `TPL_KICK_DRIFT`(ABI 7,`executor.cu`);
  `runtime/executor.lower(..., fusion_plan=)` 按 V1-2 accepted 组发射 V1-1 模板;发射序 = **组收缩后的拓扑序**
  (`analysis/fusion.condensed_order`);成员 cv record 排成连续块(同 ABI 5 energy partial 块)。
- trace:C 侧对融合发射按发射级计写槽,`_reconcile_fused_writes` 按 IR 成员输出补齐到逐实例,对账仍逐实例。
- `run(extra_records=)`:额外批量拷回逐算子 energy partial,供身份变换 gate 比中间量(02 §5.3)。
- `session.run_spec(fuse=True)`:落盘 `fusion_plan.json`;基准 `run_c0c3.py --fuse`、`--prewarm-steps`。

## 身份变换 gate(`tests/md/test_fused_identity.py`,181 2080 Ti)

| 体系(200 步) | record + 逐算子能量分量 最坏 | 末态最坏 | 每步发射 / kernel |
|---|---|---|---|
| md64(只有 VV 链可融合) | 0(逐位相同) | 0 | 11→10 / 17→16 |
| md64 + 4 distance + 4 contact | 1.1e-15 | 5.8e-16 | 17→10 / 32→15 |
| md64 + 16 + 16 | 2.7e-15 | 3.1e-16 | 41→10 / 92→15 |

容差 `tolerance/kernelcraft-v1/base.json#fused_vs_unfused_{record,state}`(tau 1e-9)。trace 逐实例写次数与 IR 一致,同步次数不变。
全套:181 与 fulda 下 `pytest compiler/kernelcraft/tests` 均 179 passed, 2 skipped。

## 测速(正式;B1 unfused 与融合同一代码、同一时段)

`run_v13.sh <机器>`:K0/K2/K8/K32 × N 1000/4096;预热 200、计 2000、重复 3 次;计时前空跑 2000 步丢弃。
启动前:181 GPU 0 %,CPU 负载 32(他人作业);fulda 0 %、无计算进程。181 约 4 分钟。

p50 ms(B1 → 融合,加速比;每步 kernel 数):

| 机器 | N | K0(11→10) | K2(16→15) | K8(31→14) | K32(91→14) |
|---|---|---|---|---|---|
| 181 2080 Ti | 1000 | 0.300 → 0.301(1.00×) | 0.321 → 0.327(0.98×) | 0.387 → 0.328(1.18×) | 0.658 → 0.333(**1.98×**) |
| | 4096 | 3.154 → 3.200(0.99×) | 3.188 → 3.210(0.99×) | 3.286 → 3.220(1.02×) | 3.563 → 3.230(1.10×) |
| fulda 5090 | 1000 | 0.115 → 0.114(1.01×) | 0.130 → 0.129(1.01×) | 0.175 → 0.130(1.35×) | 0.357 → 0.132(**2.69×**) |
| | 4096 | 1.074 → 1.073(1.00×) | 1.089 → 1.088(1.00×) | 1.134 → 1.088(1.04×) | 1.316 → 1.092(1.20×) |

重复间差:fulda K32 N=1000 unfused 0.357/0.357/0.356、融合 0.132/0.132/0.132。B1 本次重测与 V1-0 正式值吻合(181 K32 N=1000 0.658 vs 0.668)。

## 读法

- **融合后 CV 的边际成本基本消失**:5090 N=1000 时 K32 融合 0.132 ms ≈ K2 的 0.129 ms;N=4096 时 K32 融合比 K0 只多 1.8 %
  (未融合时多 23 %)。2080 Ti 同样规律(K32 融合 0.333 vs K2 0.327)。收益来自 32 个 CV 的 ~77 次 kernel 发射合成 4 次。
- 收益随 LJ 占比上升而变小(N=4096 只有 1.10× / 1.20×),符合预期:融合不碰 LJ。
- K0/K2 只有 VV kick∘drift 链被融合(省 1 次发射),速度不变;181 上 K0/K2 融合版慢 0.2–1.5 %,运行时 181 CPU 负载 32,
  这点差别是噪声还是链式 kernel 真慢,**未判定**(5090 上 ≤ 1 %)。
- 这只是 B3("fusion only, ordinary launches")的第一批数;B2(Graph only)、B4/B5 与负例属 V1-4…V1-7。

## 遗留

- 融合约束仍只能经 API 传入(`fusion_constraints`)。
- 融合组按 V1-2 规则"能合就合",还没有 cost model 判断该不该合(V1-6);负例未构造。
- sm_86/89 未测。
