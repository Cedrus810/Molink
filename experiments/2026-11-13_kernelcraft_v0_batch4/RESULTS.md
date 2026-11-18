# KERNELCRAFT V0 批次 4:执行器 + trace(2026-11-13)

## 测了什么

03 批次 4 验收:① trace 与实际执行逐条对得上;② 无 fusion 连续 NVE 积分、能量记录正确。

- 体系:64 粒子(4×4×4 网格,间距 0.5 nm,抖动 ±0.03),PBC 盒 2.0 nm;
  算子 bond(8 键)+ LJ(cutoff 0.95)+ cv_distance + cv_contact + rmsd 观测;
  VV,dt 0.002 ps,200 步,每 10 步记录。spec 与测试:`compiler/kernelcraft/tests/md/test_nve_short.py`。
- 对照物:`verification/reference_md.py`(CPU float64 oracle 整步 VV,同一计划语义,不共享代码)。
- 比较的量:record(energy_total kJ/mol、cv_value、rmsd nm)与末态坐标/速度。

## 结果

```
181 2080 Ti(sm_75):pytest compiler/kernelcraft/tests → 141 passed, 1 skipped
fulda 5090(sm_120):pytest tests/kernels tests/md      → 27 passed(运行前 0 %、无计算进程)
```

GPU 执行器 vs CPU 参考(2080 Ti):

| 量 | 实测 | 序列范围 |
|---|---|---|
| energy_total@t+1 | 相对 8.8e-14(逐点;测试改按序列最大值归一) | −10.1 … 245.9 kJ/mol |
| cv_value.cv_c@t+1 | 4.2e-16 | 4.09 … 19.26 |
| cv_value.cv_d@t+1 | 2.3e-16 | 0.817 … 1.104 nm |
| rmsd.rmsd@t | 3.5e-15 | 0.0083 … 0.251 nm |
| 末态坐标 / 速度 | 4.4e-16 nm / 3.7e-15 nm/ps | 量级 ~1.5 |

误差随步数:max|Δx| = 1.7e-18(1 步)、6.9e-18(10)、2.2e-16(50、100)、4.4e-16 nm(200)——
0.4 ps 内未见轨迹放大(最大位移 0.55 nm,不是静止体系)。测试容差 1e-9(相对序列量级),约为实测的 1e4 倍。

trace 核对(200 步):同步边界 201 次(boot 1 + 每步 1);每条发射恰 200 次;发射序 = IR topo 全序;
逐实例写次数 = 由 IR 推出的期望(例:forces@t+1 1000 = 5 写者 × 200;forces@t 5 = boot 力块;
positions@t+1 200),无不一致。

单步 timeline(2080 Ti,step 0,相对 step 起点):vv_v_half 0.002–0.075 ms … lj_cutoff 0.107–0.253 …
**rmsd_observer 0.288–0.976 ms(16 原子,占一步大半)** … energy_reduce 至 1.004 ms。性能不在 V0 验收范围,仅记录。

## 实现取舍(与文档的差异,未经用户确认)

- 03 文件表写 `runtime/executor.py`;O-2/A-5 要求执行器 C++、Python 不进每-step 路径。
  实现:多 step 循环在 C++(`backends/cuda/kernels/executor.cu` 的 `kc_exec_run`),
  `runtime/executor.py` 只做 IR → 发射表与一次调用。
- SS-5 写"能量 step 末宿主端按算子表序求和";实现为设备端单线程按算子表序求和
  (同样固定顺序、run_to_run 确定,省每步一次 D2H)。
- ~~动能不在 record 里~~ → **已补(同日,用户:"可以 加进IR 看看")**:前端恒插入
  `kinetic_energy` 观测(读 velocities@t+1 → kinetic_energy@t+1)。GPU vs CPU 动能相对差 3.1e-16。
  同一 64 粒子 200 步:U 在 −10.1…245.9、K 在 114.6…370.5 kJ/mol 间摆动,H = K + U 在
  360.366…360.541 kJ/mol(幅度 0.18,约 0.05%),200 步内向下 0.17。下降来自截断跳变还是步长,
  本批次未区分,属批次 5 漂移统计。全套 141 passed / 1 skipped(2080 Ti,ABI 3)。
- LJ 为 plain truncation(SS-6),对穿越 cutoff 时能量有跳变,NVE 漂移判据在批次 5 需考虑这点。
