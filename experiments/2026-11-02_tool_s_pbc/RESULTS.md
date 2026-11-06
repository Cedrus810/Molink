# Tool S 周期体系支持（2026-11-02，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.4。脚本 `run_pbc.sh`；运行目录 `runs/20261102T133623/`（`summary.txt`、各测试原始输出、构建日志）。
跑前负载 0.1 / 80 线程，GPU 0%，无计算进程；无 shim。

## 修了什么

M3 对周期体系直接拒绝：OpenMM reorder 时把粒子平移整盒长，`posq` 里是平移后的坐标，Tool S 用裸坐标会静默算错。
现在 `abi.tool_s` 的 gather 先还原平移，给模块的坐标 = `getState(Positions)` 返回的坐标：
`posq (+posqCorrection) − ox·a − oy·b − oz·c`（与上游 `getPositions` 同一盒矢量来源、同一运算顺序）。
`posCellOffsets` 的设备副本每次力评估与宿主比对、变了才上传（照上游 `CommonCalcConstantPotentialForceKernel`）。
依据：上游 36a30cb 源码里 offsets 在 5 处变化，其中 `setPositions`（未触发 reorder 时）与 barostat 还原不通知 reorder listener。
模块本身不变；最小镜像不支持（`setUsesPeriodicBoundaryConditions(true)` 报错）。

## 结果

| 测试 | 结果 | 对照 M4 运行 |
|---|---|---|
| `test_tool_s_cuda` | **113 PASS / 0 FAIL** | M4 输出里只有 1 行不见了：旧的"periodic system rejected"（被新的最小镜像开关检查取代）；其余非周期部分逐字相同 |
| `test_kokkos_force_cuda` | 83/83 | 0 行不同 |
| `test_m4_plan_cuda` | 37/37 | 只差 order 目录路径和两行计时（计时每次都不同） |

新增 `runPeriodic`：single / mixed / double × 立方 / 三斜，300 粒子初始大多在盒外。真值 = Reference + CEF（裸坐标）在被测 Context 报出的坐标上求值；判据 = float 舍入上界（推导同 M3）。

- 4 个检查点（初始、600 步后、`setPositions` 后、`loadCheckpoint` 后）× 6 组，能量和力全部在判据内。最大力误差 6.4e-5（判据 9.7e-5–1.1e-4）。
- **原问题在同一次运行里复现**：同一 Context 里挂的 CUDA CEF 直接读 `posq`（即 M3 之前 gather 的读法），与真值差 2.2e4–2.7e5 kJ/mol（判据 0.01–4.5）。在要求平移的 3 个检查点 × 6 组里全部出现，说明测试确实走到了还原路径。
- `loadCheckpoint` 后的能量和力与存档时逐位相同（6/6）。

## 读法与局限

- **`setPositions` 那一检查点**：宿主 offsets 清零但不 reorder，设备副本必须跟着清零，否则坐标会差整盒长。本次通过，但没有跑"不同步"的对照来证明它确实拦得住，只是由构造推出来的。
- **测试体系的轨迹本身不物理**：电荷 ±0.1、LJ ε=0，异号粒子没有排斥，600 步后能量从约 9e3 升到约 2.4e5 kJ/mol（粒子飞散）。这不影响本测试：对照在同一坐标上做，判据随坐标量级缩放。但这些数不能当物理结果看。
- **语义后果**：模块拿未折回的坐标，粒子扩散时坐标值持续变大，float 坐标的绝对精度随之下降（ulp 正比于 |x|）。这是"Tool S 用裸坐标 + float 契约"本身的后果，不是本次引入的。

## 补测：barostat 还原 offsets 的路径（2026-11-02 第二次运行 `runs/20261102T135950/`）

上游 `MonteCarloBarostatImpl::updateContextState`：每次尝试先 `setPeriodicBoxVectors`（有非零 offsets 时 getPositions + setPositions，offsets 清零），被拒时 `restoreCoordinates` 把 offsets 恢复成非零，**不通知 reorder listener**。要验的是"拒绝 + 此刻 offsets 非零"之后的那次力评估：此时设备副本是 0（试探求能量时传上去的），宿主是恢复后的非零值。

`runBarostat`：mixed，立方 / 三斜，300 粒子（7³ 格点 + LJ 排斥，物理上稳定；每粒子随机平移 {-1,0,1} 个盒矢量），`MonteCarloBarostat` 频率 1（每步尝试），`LangevinMiddleIntegrator`，1000 步，每步都对照 Reference。按"盒体积变没变 / 读 posq 的 CEF 是否偏离真值"分三类：

| 盒子 | 拒绝且 posq 被平移（目标路径） | 拒绝、未平移 | 接受 | 最大 误差/判据 |
|---|---|---|---|---|
| 立方 | 1 步，0 超差 | 497 步，0 超差 | 502 步，0 超差 | 0.625 |
| 三斜 | 3 步，0 超差 | 526 步，0 超差 | 471 步，0 超差 | 0.917 |

- `test_tool_s_cuda` 121/121；之前 113 条的输出与第一次运行逐字相同（只多了这 8 行）。`test_kokkos_force_cuda` 83/83、`test_m4_plan_cuda` 37/37 无回归。
- **覆盖很薄**：目标路径 1000 步里只出现 1 次（立方）和 3 次（三斜）。原因是这种事件只出现在每次 reorder（约 250 步一次）之后、第一次接受之前；接受率约 50%。
- 和 `setPositions` 检查点一样，没有跑"不同步"的对照，"若不同步会差整盒长"是由构造推出来的。
- 三斜的最大误差/判据到了 0.917（出现在接受步）。判据是推导出来的舍入上界，没有超；但余量比非 barostat 的检查点小，原因没查。
