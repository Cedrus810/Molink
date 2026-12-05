# A. 组合示例：已有 JAX 势 + KERNELCRAFT bias（2026-11-27 开工）

计划 `docs/PLAN_2026-11-27_MOLINK_NEXT_IMPLEMENTATION.md` §A。工作目录本目录;运行记录在 `run_180/`(180,
CUDA mixed,shim 开,插件 `b6-20261127T102558`,PJRT 插件用 NFS openmm_dev 的 xla_cuda12 只 dlopen;
Python 用 180 本地 openmm_dev 副本,只读)。

## 结论(2026-11-27 整理)

| 步 | 结果 | 节 |
|---|---|---|
| A0 准备 | 计划导出、driver、对拍脚本;KERNELCRAFT `test_force_region.py` 13 passed | A0 |
| A1 接线(180) | 四臂 `molink run` 都退出 0,Force 与组符合预期 | A1 |
| A2 分组正确性(180) | JAX 组、bias 组、组间求和、融合对不融合、改参全部 PASS;两处界在初始构型退化为 0(待用户定) | A2 |
| A3 改参与续跑(180) | 同历史两次直接跑**不逐位相同**(400 步差 4.1e-5);读回 checkpoint 逐位;续跑对续跑在 400 步过、300 步超(单样本噪声,待用户定);k×3 经 checkpoint 带过去;NVE 漂移与 pair_mlp 单独跑相同 | A3 |
| A4 计时(fulda 5090) | 32 个 CV:不融合约 +218 µs/步、原生约 +190 µs/步(两次一致);融合量不出(落在 Context 间固定差 ±20–40 µs 内)。2、8 个 CV 三种做法谁快,用"每臂一个 Context"量不出 | A4、A4 补测 |

**注意 K 的两种定义**:A0–A3 的 `K2/K8/K32/` 是"K 个 distance + K 个 contact"(计划原稿写法);A4 的 `perf_K2/K8/K32/`
是"K 为 CV 总数,一半 distance 一半 contact"(同 DHFR,A4 时改)。

待用户定的:A2 两处退化为 0 的界要不要加舍入底;A3 续跑判据的单样本问题;要不要做"同一 Context 里切换 bias"的计时。

## 0. 脚本（新增,全在实验目录,未动主线代码）

| 文件 | 内容 |
|---|---|
| `make_bias.py` | A0.1:water306 构型上选 bias,`force_region.export` 导出 fuse=False/True 两份文本计划 + `bias.json`(CV 集合、globals、计划绝对路径、box)。cost_consts 用 11-22 D6 在 2080 Ti 的标定缓存(ABI 11;当前库 ABI 12 只新增 torsion 算子,不改既有 kernel 时序——此判断属 Claude 推断);openmm_native 预测用 DHFR 实测 ≈12 µs/CV 线性外推(给定,未实测) |
| `combo_driver.py` | A0.2:`molink run` 的 driver。water306 基础上按 `MOLINK_COMBO_MODE`(fused/unfused/native/none)把 bias 加进 group 2:native = `CustomBondForce`/`CustomCVForce`(同 openmm_seam:118-138,r0=0.5 写进能量式、开 PBC);fused/unfused = `MOLINKForce("abi.module")` + `libkernelcraft_module.so`,config `{"plan_file": ...}`,bias 参数全部 addGlobalParameter。JAX 势由 manifest `jax_mlp` builder 进 group 1(instance `force_group: 1`;System 无 NonbondedForce,builder 自动加零参数的) |
| `check_groups.py` | A0.3/A2:照 CLI 同一接线建组合 System,3 个 mixed Context(估 JAX 组 Context 间噪声)+ 原生 bias double/mixed 两个参照 Context;对初始构型与自身 Verlet MD 200 步后构型读 group 1、group 2、全部组(重复 6 次)、各组单独;再做 A3.1 改参(kd0 ×3)后的同套读数。存 npz |
| `jax_ref.py` | A2 JAX 组参照:pair_mlp float64 暴力对表 + jax.grad,加导出函数 CPU float32(同 jaxmlp_base §3 的 `pair_mlp_ref.py`,容量 46665) |
| `judge.py` | 判据(纯 numpy):JAX 组 ≤2·max(cpu32 差, N);bias 组能量 ≤√3·δx·Σ‖F‖、力 ≤2×mixed−double 噪声;组间求和 ≤2×重复噪声(6 次);fused 对 unfused 互比;改参两判 |
| `runcheck.py` | A3:`csv`(逐行比 energies.csv)、`readback`(载入 checkpoint 读回坐标/盒/分组能量力/参数值;可 `--set-k NAME,3` 改参写回)、`cmp`(两份 readback 逐位比) |
| `run_180.sh` | A1–A3 编排(stage 可分跑) |

## A0 记录(181,本机,CPU)

环境:kasuga01,2026-11-27,openmm_dev Python 3.12.13,numpy 2.4.6(见各 `K*/make_bias.log` 头)。

bias 选法(确定性;O = 102 个氧原子序号表):
- distance c=0..K−1:O[(5c)%102]–O[(5c+2)%102],d0 = 初始构型最小镜像距离(**不加** +0.1 nm,计划硬约束),k=50.0+c;
- contact t=0..K−1:组 A=O[(7t+1..3)%102] × 组 B=O[(7t+5..7)%102],r0=0.5 nm、p=6,c0 = 初始构型 Σ1/(1+(r/r0)^6),k=2.0+t。

### K=2(=正确性组,2+2)

`make_bias.py --out K2 --k 2`(导出时间含 NFS 冷启动 import ~4.5 min,export 本体 23.3 s / 6.9 s):

| 计划 | 发射数 | kernel 数 | backend_choice |
|---|---|---|---|
| unfused | 6 | 12 | openmm_native(预测 48.0 µs;kernelcraft fused/unfused 55.9) |
| fused | 4 | 4 | kernelcraft:fused(预测 21.7 µs;unfused 55.9、native 48.0) |

K2 构型值:distance (0,6) d0=0.8973、(15,21) d0=0.7555 nm;contact c0=1.7079、2.1243。
注:`cost.select` 没有拆掉 fused 计划的融合组(fuse=True 时 chosen=kernelcraft:fused)。
native 预测值是 4 个 CV×12 µs 的外推,CV 数比 DHFR 的 K=2(2 个 CV)多,外推偏保守,只作记录不作判据。

### K=8 / K=32

`make_bias_K8_K32.log`(同 `K*/make_bias.log`):

| K | 计划 | 发射数 | kernel 数 | backend_choice(预测) |
|---|---|---|---|---|
| 8(8+8) | unfused | 18 | 42 | openmm_native 192.0 µs(vs kernelcraft 199.0) |
| 8 | fused | 4 | 4 | kernelcraft:fused 21.8 µs |
| 32(32+32) | unfused | 66 | 162 | openmm_native 768.0 µs(vs kernelcraft 771.6) |
| 32 | fused | 4 | 4 | kernelcraft:fused 21.8 µs |

fused 计划发射数不随 K 增长(4),与 DHFR 一致;unfused 发射数 = CV 数 + 2(力清零、energy_reduce)。
这里 K=8 是 8 distance + 8 contact = 16 个 CV:unfused 18 / 42 与 DHFR 第 2 步对照(同为 8 distance + 8 contact)的 18 / 42 相同;
与 DHFR 计时的 K=8(4+4 = 8 个 CV,10 / 22)不是同一个 K。A4 改用 DHFR 计时的定义(见 A4)。

### A0.4 单测

181,`KERNELCRAFT_LIB_DIR=$ROOT/build/kernelcraft-abi12 openmm_dev/bin/python -m pytest -q
compiler/kernelcraft/tests/md/test_force_region.py` → **13 passed in 12.14 s**(2026-11-27)。
改动只在实验目录里,按计划不跑全套。

B 段(用户 2026-11-27 对 B0 建环境之问答"先只做 A"):**B 暂缓**,本窗口只交 A。

## A1 接线冒烟(180)— 通过

`run_180.sh a1`(PID 21309):四臂各 `molink run` 200 步,全部退出码 0。
`run.json` 的 `force_indices` 只有 builder 的两个 Force(零参数 NonbondedForce + JaxForce,group 1);
bias 在 group 2:fused/unfused = 1 个 MOLINKForce(index 0,driver 自带 0 个其他力);native = 4 个 Custom*;none = 无。
`check_groups` 打印的 System 全部 Force 与组符合预期。ms/step(整次调用,含首评估 warmup):fused 7.61、
unfused 8.11、native 8.90、none 7.68(200 步的短调用,不作计时结论)。

## A2 分组正确性(180,groups_*.npz + 逐臂 jaxref_*.npz;judge_*.log)

构型:driver 初始(phaseA md 后构型);自身 Verlet 200 步后(原子重排,有分子跨周期边界;
bias 最小镜像,原生对照开 PBC)。注意:**每臂的 MD 后构型不同**(轨迹从第 1 步就分叉),参照必须逐臂算
(第一版只算了 fused 的参照,别的臂全错,已修)。

| 判据 | fused | unfused | native | none |
|---|---|---|---|---|
| JAX 组 E(初始/md)| PASS 1.37e-5 / 1.67e-7 | PASS 1.37e-5 / 2.0e-7* | PASS / 1.5e-6* | PASS / PASS |
| JAX 组 F | PASS | PASS | PASS | PASS |
| bias 组 E(√3·δx·Σ‖F‖)| initial 界=0,实测 5.8e-15;md PASS 1.4e-8 | 同左 | initial 界=0,实测 5.0e-14;md PASS | — |
| bias 组 F(2×mixed−double)| PASS 比值 ≤0.79 | PASS | PASS | — |
| 组间求和 E | PASS | PASS | md 噪声=0,实测 1.4e-14(界 0)| PASS |
| 组间求和 F | PASS | PASS | PASS | PASS |
| 融合 vs 不融合 group 2 | E 初始逐位 0、md 1.1e-9 ≤ 5.5e-7;F ≤ 0.04×噪声 | | | |
| A3.1 改参 kd0×3 | group 2 = 原生新 k(界内):E 差 2.6e-8、F 比 0.37;group 1 不动:E 差 1.4e-14 ≤ 2×N;改参生效(ΔE 0.0026)| 同 PASS(E 2.5e-8)| 同 PASS | 跳过(无 bias 参数)|

*unfused/native 的 md JAX E 用逐臂参照后从 FAIL 变 PASS(见上,参照 bug)。
两处界退化为 0(initial bias E、native md 组间和):d0/c0 取初始构型值 → 初始 bias 力恒 0 → 一阶界 = 0;
同 Context 重复求值逐位相同 → 重复噪声 = 0。实测差都是 double 纯舍入(≤5e-14)。
**拟加二阶/求和舍入底,待用户确认**(见对话 2026-11-27;未确认前 RESULTS 不升为正文)。

## A3 改参数与续跑(180,a3_*;run_180.sh a3,PID 23763)

1. **改参数**(Context 上 setParameter):见 A2 表末行(在 check_groups 的同一取证里做完),fused/unfused/native 全 PASS。
2. **确定性基线**:同初态同 seed 一次 400 步跑两遍(once_a/once_b):**不逐位相同**。
   最终坐标 max|dx| 3.75e-7;energies.csv 各记录步 total 差:100 步 6.5e-7、200 步 2.4e-5、300 步 2.0e-6、400 步 4.1e-5。
   → 与 jaxmlp_base §6 一致:JAX 路在 GPU 上不保证逐位可复现。续跑判据因此走"逐记录步 ≤ once_a−once_b 同步差"这一支。
3. **续跑**:split 200 步 → `a3_split_e` 上 readback 载入 checkpoint、读回与 split 的 step 200 行**能量逐位相同**
   (E_all 251.40821797477562 = csv 行;坐标逐位;group 2 力逐位;group 1 力差 3.0e-5 = JAX 路运行间噪声);
   然后 setParameter kd0×3 写回 checkpoint(备份 .bak),拷成 split_r1/r2 各续到 400 步。
   - 两份都写 "resuming … at step 200"(a3_resume_log.txt);
   - **续跑对续跑**:记录步 total 差:300 步 5.5e-6、400 步 8.8e-6;坐标 max|dx| 1.2e-8;group 2 力末帧逐位。
     对"逐记录步 ≤ once_a−once_b 同步差":400 步 PASS(8.8e-6 ≤ 4.1e-5);**300 步超**(5.5e-6 > 2.0e-6)——
     once_a−once_b 在 300 步碰巧取得小值(它自己在 200 步是 2.4e-5)。按 400 步整段包络比:
     r1−r2 ≤ 4.1e-5 = once 的 400 步差 → 过。属判据样本噪声问题,同 jaxmlp_base §1 的教训(单样本估噪声偏小),
     如实记录,不当失败,也不改判据(等用户)。两条续跑共用同一份 200 步历史(同一 checkpoint 的拷贝),判据参照的是独立跑的 once 包络,不是自比。
   - 续跑后 p_kd0 = 150.0(两份,runcheck 读回):k×3 经 checkpoint 带过去 ✓。
   - 直接跑对续跑(诊断,非判据):末帧差 35 kJ/mol(纯 OpenMM 就有这种分叉,见续跑调查)。
4. **能量守恒**(400 步 NVE 总能量漂移,只报数):
   once_a 步 100→400:1732.2384 → 1732.2434,**+5.1e-3**(与 jaxmlp_base §6 `pair_mlp` 单独跑 400 步 5e-3 一致);
   split_r1 步 100→200→400:1732.2384 → 1732.2377 → 1732.4614。步 200→300 段 +0.2226 是 kd0×3 的势能阶跃
   (改参写进 checkpoint 后续跑的第一段,不是漂移),步 300→400 段 +1.0e-3;数值漂移本身与 once_a 同量级。

## A4 计时(fulda 5090)

用户 2026-11-27(对"要我写 A4 的 fulda 计时计划表吗?"):"跑一下"。本节由 molink-44 窗口做。
运行 `run_fulda.sh` → `run_fulda/20261127T191008/`(PID 3070401,19:10–19:12,exit 0;开跑前 fulda 负载 0.00、GPU 0 %;
用前用后通知 openmm-ES)。插件 b6、shim(jaxmlp_base/build/shim,8.5.2 走 `_v2`)、KC 模块 `kc_module-abi12`(含 sm_120)。

**与 A0–A3 不同的地方**:
- K 改用 DHFR 的定义(K = CV 总数,K//2 distance + K−K//2 contact)。`make_bias.py` 加了 `--total`(默认行为不变,改前快照
  `make_bias.py.before_a4`);计划在 `perf_K2/`、`perf_K8/`、`perf_K32/`。A0 的 `K2/K8/K32` 是"K 个 distance + K 个 contact",不动。
- 计时前的能量核对放在 MD 后构型上:初始构型上 bias 力为 0、一阶界退化为 0(A2)。做法:`none` 臂先跑 500 步,把它的坐标、
  速度设给所有臂,再核对、再各臂预热 500 步。
- pair_mlp 在 fulda 上 jaxc 重编 sm_120(15 s,`models/pair_cubic_sm120/`)。

脚本 `perf_a4.py`:协议同 DHFR `md_perf.py`(10 轮 × 2000 步,预热 500,每轮打乱顺序,与 `none` 配对,bootstrap 95%)。
Verlet 0.5 fs NVE,CUDA mixed。

计划(`perf_K*/make_bias.log`):

| K | 不融合 发射 / kernel | 融合 发射 / kernel |
|---|---|---|
| 2(1+1) | 4 / 7 | 4 / 4 |
| 8(4+4) | 10 / 22 | 4 / 4 |
| 32(16+16) | 34 / 82 | 4 / 4 |

(发射数与 DHFR 同 K 相同;DHFR 融合是 4 / 6。)

计时前核对(MD 后构型,group 2 能量,判据 ≤ 2 × √3·2⁻²⁴·max|x|·Σ‖F‖,同 md_force_region §3):6 项全 OK
(K=2 |dE| 5.6e-7 / 界 8.2e-6;K=8 3.5e-7 / 2.8e-5;K=32 2.6e-6 / 4.2e-4)。

结果(`none` 中位数 0.4463 ms/步):

| K | KERNELCRAFT 不融合 | KERNELCRAFT 融合 | OpenMM 原生 |
|---|---|---|---|
| 2 | +52.0 [+47.1, +56.8] µs | +0.5 [−5.5, +6.6] µs | **−36.3** [−43.4, −30.8] µs |
| 8 | +24.4 [+20.0, +28.8] µs | +6.8 [+3.8, +9.4] µs | **−9.2** [−12.5, −6.4] µs |
| 32 | +217.3 [+213.1, +221.7] µs | **−23.4** [−27.1, −19.8] µs | +194.1 [+189.8, +198.9] µs |

一次性成本:导出 0.22–0.69 s;建 Context 0.47–2.83 s(原生最慢,K=2 2.83 s);第一次力评估 none 0.213 s(PJRT 首次执行),其余 0.001 s;
10 个 Context 同在一个进程时 GPU 显存 1028 MiB(本进程合计,没有分臂)。

**读法(如实)**:
- 出现了三个负值(多算了 bias 反而更快),且不融合 K=2(+52)比 K=8(+24)还贵:这些在物理上说不通。
  bootstrap 区间只反映"同一 Context 轮与轮之间"的波动(±3–5 µs),**反映不了 Context 与 Context 之间的固定差**。
  从数据看,这种固定差至少有 ±40 µs 量级(推断:JAX/PJRT 那段每个 Context 的执行或调度不同;没查)。
- 所以在 water306 + pair_mlp(0.45 ms/步)上,只有两条结论站得住:
  - 32 个 CV 时,不融合(+217 µs)和原生(+194 µs)明显贵,远超 ±40 µs;
  - 融合计划在 2 / 8 / 32 个 CV 下都落在这 ±40 µs 的带里,看不出随 K 增长(DHFR 上融合 32 个 CV 是 +18.5 µs)。
- K = 2、8 时三种做法之间的差,小于 Context 间固定差,**不能下结论**。
- 要分开这部分,需要同一臂建多个 Context(例如 3 个 `none`)量 Context 间差,或者每个 Context 交替换计划。没做,等用户定。

### A4 补测:Context 之间的固定差(用户 2026-11-27 对"要我跑这一组吗?"答"可以")

`PERF_ARGS="--none-copies 3" run_fulda.sh` → `run_fulda/20261127T192951/`(PID 3073436,19:29–19:32,exit 0;开跑前 fulda
负载 0.00、GPU 0 %,用前用后通知 openmm-ES)。同上一次,只多建两个只有 JAX 的 Context(none2、none3);所有 Context 都是新建的。
计时前核对 6 项全 OK。

| 臂 | 第 1 次(vs none) | 第 2 次(vs none) | 第 2 次 vs 3 个 none 的均值(435.5 µs/步) |
|---|---|---|---|
| none | 0 | 0(449.5 µs/步) | +14 |
| none2 | — | −21.4 [−26.4, −16.5] | −7 |
| none3 | — | −22.2 [−28.0, −16.5] | −7 |
| kcu_2 / kcf_2 / omm_2 | +52.0 / +0.5 / −36.3 | −16.2 / +18.3 / −53.3 | −4 / +31 / −41 |
| kcu_8 / kcf_8 / omm_8 | +24.4 / +6.8 / −9.2 | +17.1 / −1.1 / −3.8 | +33 / +10 / +10 |
| kcu_32 / kcf_32 / omm_32 | +217.3 / −23.4 / +194.1 | +219.3 / −29.0 / +188.9 | +231 / −16 / +203 |

读法:
- **三个完全相同的 JAX-only Context 之间就差约 22 µs/步**(none 对 none2、none3;区间不重叠)。同一臂换一次 Context,
  K=2 不融合从 +52 变成 −16、融合从 +0.5 变成 +18:Context 间固定差在这个体系上是 ±20–40 µs 量级,比融合计划的开销大。
  原因没查(推断:JAX/PJRT 那一段每个 Context 的执行或内存布局不同;第一个建的 Context 带 PJRT 首次初始化,建了 4.8 s)。
- 两次都站得住的结论:32 个 CV 时不融合 +217 / +219 µs、原生 +194 / +189 µs,两次一致;融合 32 个 CV 两次都落在固定差的带里
  (−23 / −29 µs),即附加成本小到这个方法量不出,与 DHFR 融合 32 个 CV +18.5 µs 不矛盾。
- K = 2、8 时三种做法谁快,用"每臂一个 Context"的方法在 water306 + pair_mlp 上**量不出**。要量,得在同一个 Context 里切换 bias
  (例如同一 Context 用全局参数把 k 置 0 / 恢复,或换计划),不是多跑几轮。没做。
