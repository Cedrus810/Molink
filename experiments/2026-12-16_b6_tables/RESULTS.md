# B6 分段表更新与多表验收：P1.2（2026-12-16）

用户 2026-12-16："自己顺着补代码去"（底座计划 P1.2：覆盖多表、局部更新、同步与异步生效步号，恢复后与全表更新对照）。

## 设置

- **构建**：MOLINKForce 改用 B6 构建 `projects/openmm-kokkos/build/b6-20261127T102558`，带 `setTableValuesRange`。
  MOLINK 此前的实验一直用更早的 `mb-20261120T163052`，那个构建没有这个接口。
  KERNELCRAFT 模块不变（`build/kc_module-abi15`，含 P1.1 的改动）。
- **入口**：`kernelcraft_region` 新增实例键 `async_execution`，即 `MOLINKForce.setAsyncExecution`。
- **`b6_entry.py`**：kernelcraft_region 的 build，加上一个进程内方法 RangeUpdate。每个 update 边界：
  - ang 表只改一段：偏移 (7k) mod 30，长 10；
  - dist 表整表 × (1 + 0.05k)。
  - mode `range` 时 ang 用 `setTableValuesRange` 只传那一段；`full` 时整表传。
  - 状态是两张表与 k，随 checkpoint 存取。
- **体系**：8 粒子链，LangevinMiddle 300 K，CUDA mixed + DeterministicForces。
  调度为 P0.3 的 schedule：report 50、update 100、save 250。两张表：
  - ang：cv_table_bias angle，20 节点；
  - dist：cv_table_bias distance，30 节点。

## 结果（kasuga01 2080 Ti，GPU 空闲；`run_k01.sh`，`k01_20261216T095818/`）

**① `check_b6.py`：生效步**

同步、异步执行各做 5 轮。每轮先走 37 步、对 oracle；再做一次 RangeUpdate，不走步直接再读，对 oracle（新表）。

- 20 次比较全 PASS（|dE| ≤ 4.4e-16，max|dF| ≤ 1.4e-6），所以更新在下一次力评估生效。
- 每次 Force 里的表（`getTableValues`）都与方法手里的整表逐位相同，说明分段写入只改了那一段。
- 同步与异步的数字逐位相同。

**② `molink run` 1000 步：`compare.py`**

基准是 range + 同步、连续跑。

| 对照 | energies.csv | events.csv | 最终表 |
|---|---|---|---|
| full + 同步 | 逐字节相同 | 相同 | 逐位相同 |
| range + 同步，400 步 + 续跑 | 逐字节相同 | 只多 `400,save,unscheduled(end)` | 逐位相同 |
| range + 异步 | 逐字节相同 | 相同 | 逐位相同 |
| full + 异步 | 逐字节相同 | 相同 | 逐位相同 |
| range + 异步，400 步 + 续跑 | 逐字节相同 | 只多那一行 | 逐位相同 |

**PASS**。对照脚本第一版把 events.csv 逐字节比较，续跑那两份因为多了额外快照的一行判成不同，这一行正是 P0.3 设计要标出来的；
改成去掉标 unscheduled 的行再比较，并把它列出来。

## 没做

- 多 Context 下的 B6：P1.1 用的是 mb 构建。
- 分段写入相对整表写入的计时：表小，不能说明问题，没测。
- openmm-ES 那边的 OPES 表接 B6：属于 openmm-ES。
