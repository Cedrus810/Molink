# KERNELCRAFT V1-6:Cost model v1 + 负例(2026-11-15)

用户:"可以"(2026-11-15,对"下一步按计划是 V1-6 … 要我接着做吗?")。计划 `docs/KERNELCRAFT_V1_PLAN_DRAFT.md` §4 V1-6。
**最终结论以文末"修正后正式验证"一节为准**(两台各 3 次重复,分段线性标定)。前面各节是过程记录:181 冒烟(单次重复,两点直线模型)、
fulda 第一轮正式(3 次重复,两点直线模型,发现选错)。用户:"好了 fulda 开始"、"可以"(对修正方案)。

## 负例怎么找的

- 先试"一批 contact 里混一个大 CV、三段模板的空 block 浪费"(`probe_skew.py`):**不是负例**。G=256…2048 时融合仍快 2.25×…1.00×;
  大 CV 的时间主要在单 block 归约(G=2048 约 14 ms),融合前后一样,空 block 几乎免费(microbench:1024 个空 block 与 1 个同价)。
- 采用 RFC §3.1 F5 的单 kernel 方案作为新 lowering:**contact 单 block 融合** `kc_tpl_contact_block`(每算子一个 block:s → block 内归约 → 施力,
  一个 kernel、无 s scratch)。小 CV 上更快(少两次发射、少 scratch 往返);大 CV 上一个 block 串行处理全部原子对
  (RFC §3.3"可并行的工作被串行化"),比不融合慢一到两个数量级——**真实负例,不是人为构造的寄存器溢出**。
  资源实测:本批所有 kernel 都没有 local spill(kc_kernel_info),寄存器 14–58/线程,每 SM 驻留 4 个 256 线程 block。

## 做了什么

- CUDA(C ABI 10):`k_contact_block_batch` + `kc_tpl_contact_block`(op 码 15);`kc_kernel_info`(寄存器、spill、shared、
  每 SM 驻留 block 数、SM 数,读自二进制);`kc_microbench`(9 种合成测量)。
- `analysis/cost.py`:
  - `calibrate(lib)`:microbench 标定每种 kernel 的 `t_kernel = max(t_launch, t0 + c·w)`(两点拟合 + 一个检验点),w = 最忙 SM 的工作量
    (grid kernel:⌈活跃 block / SM⌉ × min(256, 最大对数);单 block kernel:max(最大对数, 总对数 / SM);distance:算子数;链:N)。
  - `select(ir, fplan, model, beam=4)`:每个 batch 组用 greedy 两两合并 + beam 划分子组,每个子组在 unfused / 三段 batch / 单 block 中选预测最快的;
    不在任何组里的可融合 CV 也评估单成员 lowering;chain 组比较融合与否;子组再过一次 FL 合法性检查;有 spill 或驻留数为 0 的 lowering 不可选;
    决定与各选项预测时间写进计划(`decisions`,RFC §14 Explain Plan)。
  - `predict_plan`:计划中 CV + VV 链部分的预测时间(其余算子不随融合计划变,不计)。
- `session.run_spec(cost_consts=)`、`run_c0c3.py --fuse --cost <常数表>`;常数表见 `consts_181.json`(`calibrate.py`)。

## 标定(181 2080 Ti,`consts_181.json`)

| kernel | t0 µs | c µs/单位 | 检验点误差 |
|---|---|---|---|
| contact s(grid) | 1.21 | 0.0895 / 对 | −1.8 % |
| 单 block 归约 | 4.09 | 0.00084 / 元素 | 0.0 % |
| contact f(grid) | 7.20 | 0.0818 / 对 | +16 % |
| 单 block 融合 | 3.81 | 0.122 / 对 | +1.0 % |
| 逐元素 kick∘drift | 1.37 | 0.00024 / 原子 | +53 %(N=10648,数据进 L2,比带宽直线快) |

t_launch 2.46 µs。原子对计算受 FP64 吞吐限制(Turing FP64 为 FP32 的 1/32):单 block 算 256 对就要 16.5 µs。
f kernel 在 256 个原子上大量 atomic 累加,大点读数两次标定之间差约 25 %(435 / 342 µs),属测量本身的波动。

## 验证(冒烟,181,单次重复;`validate.py` → `smoke_validate_181.json`)

p50 µs;"预测"只含 CV + VV 链部分,比较时看相对 B1 的增量:

| 工作负载 | B1 | 全部三段融合 | 全部单 block | cost model | cost model 选的 |
|---|---|---|---|---|---|
| K2 N=1000 | 316.4 | 311.9 | 311.5 | **309.9** | 链 + 单个小 contact 用单 block |
| K8 N=1000 | 379.7 | 312.1 | 308.1 | 308.2 | 链 + distance 批量 + contact 单 block |
| K32 N=1000 | 650.4 | 318.0 | 314.2 | 314.5 | 同上 |
| skew256 N=4096(1 个 256×256 + 15 个 8×8) | 517.9 | 230.0 | **9132.2** | **229.9** | 链 + 16 个 contact 三段批量 |
| skew512 N=4096 | 1050.0 | 778.5 | **36227.8** | 778.6 | 同上 |
| big256 N=4096(只有 1 个 256×256) | 230.9 | — | —(预测 8 ms) | **229.2** | 链;大 contact 保持 unfused |

- **负例**:skew 上"全部单 block 融合"比 B1 慢 18× / 35×;cost model 不把大 CV 放进单 block,选三段批量(保留 s / 归约 / f 三个 kernel 边界),
  与实测最快持平。只有一个大 contact 时,cost model 保持 unfused(单 block 预测 8 ms vs 不融合 245 µs)。
- **不同 CV 组合 → 不同计划**:K2、K8/K32、skew、big256 四种计划各不相同(单元测试 `test_different_compositions_different_plans` 也覆盖)。
- **cost model 选的计划在 6 个负载上都是实测最快,或与最快相差 ≤ 0.1 %**(单次重复,噪声量级约 1 %)。
- **预测精度**:排序全部正确;但"不融合相对融合省多少"被高估约 30 %(K32 预测省 444 µs / 实测 333 µs;skew256 预测 394 / 实测 286;
  单 block 负例预测 +7361 / 实测 +8607)。可能来源:unfused contact 借用了 batch kernel 的常数(未单独标定)、f kernel 的延迟受限部分、
  单 stream 下相邻小 kernel 的执行重叠——**均未逐项核实**。

## fulda 5090(3 次重复;`run_fulda.sh` → `consts_fulda.json`、`validate_fulda.json`、`tests_fulda.log`)

17:00 启动(启动前 load 0.08、GPU 0 %;PID 见 `pids.txt`)。全套测试 286 passed, 2 skipped。
标定:170 SM,t_launch 1.35 µs;单 block 融合检验 0.0 %、s −2.4 %、f −15 %;**f 的两点拟合截距为负(t0 = −4.44 µs)**。

| 工作负载 | B1 | 全部三段融合 | 全部单 block | cost model | cost model 选的 |
|---|---|---|---|---|---|
| K2 N=1000 | 130.5 | 129.3 | 129.4 | 129.4 | 只融合链(单个小 contact 不融合) |
| K8 N=1000 | 175.4 | 129.5 | **127.1** | 129.5 | 链 + distance 批量 + contact **三段** |
| K32 N=1000 | 356.7 | 132.2 | **129.8** | 132.2 | 同上 |
| skew256 N=4096 | 296.3 | 145.8 | 6366.9 | **145.8** | 链 + contact 三段批量 |
| skew512 N=4096 | 454.0 | 272.6 | 25383.7 | 272.6 | 同上 |
| big256 N=4096 | 101.5 | — | — | **100.6** | 链;大 contact 保持 unfused |

- 负例在 5090 上同样成立并被拒绝:全部单 block 比 B1 慢 21× / 56×;cost model 选三段批量,与实测最快相同;单个大 contact 保持 unfused。
- **K8 / K32 选错了**:实测单 block 最快,cost model 选了三段批量,慢约 2 %(129.5 vs 127.1、132.2 vs 129.8)。181 上同样负载选对了。
  原因(已从预测记录核实到这一步):f 的标定点是 256 对(13.2 µs)与 278528 对(118.8 µs),直线外推到 64 对得 −0.04 µs,被下限截成 1.35 µs,
  三段方案预测 6.9 µs < 单 block 8.4 µs。f 在小规模受延迟限制、不是线性;**64 对时 f 的真实耗时没有实测**,
  "f ≥ 约 3 µs 时选择就会反过来"是推断。问题在模型形式(两点直线在最小标定点以下外推),不在这次测量。

## 正确性

- 单 block 计划、cost model 计划 vs B1(`tests/md/test_cost_identity.py`,md64+32cv,200 步):record 最坏 2.7e-15、末态 3.1e-16
  (容差 `fused_vs_unfused_*`,`tolerance/kernelcraft-v1/base.json` 0.4.0 加了标定记录);trace 写次数与 IR 一致。
- 单 block kernel 内组索引越界 → KC_ERR_INDEX、安全停止。
- 选择逻辑(`tests/fusion/test_cost.py`,无 GPU,固定常数):负例、单个大 contact 保持 unfused、四种组合四种计划、小 contact 用单 block、
  同输入逐字节相同、beam 加宽不变差、有 spill 不可选、no_fuse 生效。
- 全套 `pytest compiler/kernelcraft/tests`(`openmm_8.6_dev`):181 与 fulda 均 286 passed, 2 skipped(fulda 这次同时覆盖了 V1-5)。

## 遗留

- 5090 上小 contact 选错的问题已由分段线性标定修正并重验(见文末一节)。
- f kernel 在大尺寸的读数随 atomic 竞争变化,不是 w 的单一函数;单 block 负例的预测低估约 13 %。
- 寄存器 / shared / 驻留数在本模型里只用作可行性判断(有 spill 即不可选),没有进入时间公式;本批 kernel 都没有 spill,
  "因寄存器溢出而拒绝"这条路径只在单元测试里用假常数检验过。
- 计划里的 cost_model 段带有本机标定值(t_launch 等),同一常数表下逐字节可复现,换机器则不同。
- 编译(选择)耗时未单独计时:md64+32cv 一次 select 在 1 s 内(测试总时长),RFC 要求的"编译时间计入收益"留给 V1-7 一并报。

## 修正后正式验证(分段线性标定;181 与 fulda 各 3 次重复)

修正(用户 2026-11-15"可以"):
1. 标定由两点直线改为**多点分段线性**:每种 kernel 5–10 个拟合点覆盖实际尺寸(contact 从 16 对起),点间线性插值,
   最小点以下取最小点的值(不外推),最大点以上沿末段斜率;另 2–3 个检验点不参与拟合。
2. microbench 的合成 contact 几何改为近似方阵(na ≈ nb ≈ √对数)。初版固定 na = 256,小对数时 256 个线程全打在同一个 B 原子上,
   测到的是 atomic 竞争而非真实 CV 的形态。
3. 逐元素链在 L2 断崖(32768–110592 原子)附近加密标定点。

`run_v16.sh <标签>`(全套测试 → 标定 → 验证 × 3),17:06 两台同时启动(启动前 181 load 1.1、fulda 0.01,GPU 均 0 %;PID 见 `pids.txt`)。
产物:`consts_{181,fulda}_pw.json`、`validate_{181,fulda}_pw.json`、`tests_{181,fulda}_pw.log`。全套测试两台均 287 passed, 2 skipped。

标定检验点误差:s、reduce、dist 在 ±9 % 内;f +8 % / −3 %(181)、+16 % / +7 %(fulda);单 block 融合 −12 % / −1 %;
逐元素链 181 上 w=40000 仍 +68 %(L2 断崖内部),其余 ≤ 9 %。

p50 µs(3 次重复的中位数):

| 机器 | 工作负载 | B1 | 全部三段 | 全部单 block | cost model | cost model 选的 |
|---|---|---|---|---|---|---|
| 181 | K2 | 316.7 | 313.8 | 313.8 | **309.2** | 链 + 单个小 contact 单 block |
| | K8 | 381.2 | 313.1 | 309.8 | **309.3** | 链 + distance 批量 + contact 单 block |
| | K32 | 651.5 | 319.5 | 316.0 | 316.1 | 同上 |
| | skew256 | 518.3 | 231.5 | 9133.5 | 231.5 | 链 + contact 三段批量 |
| | skew512 | 1049.8 | 783.9 | 36267.4 | **783.9** | 同上 |
| | big256 | 234.0 | 231.6 | 232.2 | 232.3 | 链;大 contact 保持 unfused |
| fulda | K2 | 130.3 | 129.3 | 129.3 | **126.8** | 链 + 单个小 contact 单 block |
| | K8 | 175.1 | 129.4 | 127.1 | 127.1 | 链 + distance 批量 + contact 单 block |
| | K32 | 356.4 | 132.2 | 129.7 | 129.7 | 同上 |
| | skew256 | 296.0 | 145.7 | 6369.7 | 145.7 | 链 + contact 三段批量 |
| | skew512 | 453.8 | 272.5 | 25350.1 | **272.4** | 同上 |
| | big256 | 101.3 | 100.6 | 100.6 | **100.6** | 链;大 contact 保持 unfused |

(big256 的"全部三段 / 全部单 block"与 cost model 只差在 VV 链以外无组可改,三者是同一计划;181 上 231.6 vs 232.3 是测量噪声。)

- **V1 验收(RFC V1)**:
  - 负例:全部单 block 融合在 skew 上比 B1 慢 18–35×(181)/ 21–56×(fulda);cost model 两台都拒绝,选三段批量(保留 s / 归约 / f 边界);
    单个大 contact 两台都保持 unfused。
  - 不同 CV 组合产生不同计划:K2 / K8·K32 / skew / big256 四种,两台一致。
  - **cost model 选的计划 ÷ 实测最快:12 组中最大 1.003**(181 big256,同一计划的测量噪声);fulda 上第一轮选错的 K8 / K32 已改正。
- **预测 vs 实测(相对 B1 的增量,同一物理量)**:K 系列两台都在 ±5 % 内(如 181 K32 预测 −324 / 实测 −335 µs;fulda K32 −216 / −227);
  skew 上 cost model 计划 181 −285 / −287、−285 / −266,fulda −193 / −150、−193 / −181;单 block 负例低估 13–14 %(181 +7480 / +8615)。
- 两次在 181 上标定,s 在 256 对处读数 25.4 vs 17.3 µs(17:04 与 17:06),同一机器的标定值随时段变化约 30 %(时钟?未核实),
  但两次得出的选择相同。
