# MOLINKForce 全局参数（2026-11-02，181 kasuga01，2080 Ti）

对应 `docs/MERGE_KOKKOS_PLAN.md` §3.7。脚本 `run_glb.sh`（冒烟），PID 69200（`pids.txt`），运行目录 `runs/20261102T162125/`，
构建 `projects/openmm-kokkos/build/glb-20261102T162125/`。16:21 启动，16:28 结束，`exit=0`。无 shim，没跑 benchmark。

## 用户原话（2026-11-02）

- 对"要我先给 MOLINKForce 补上 global parameter（setParameter 下一次算力生效）吗？……这样对面可以先从路径 A 的 umbrella 开始接"答："是的  然后你告诉对面大概有什么需求 明确告诉对面增量"
- 选项问答（用哪个后端验证）：选 "restraint 加可选缩放 (Recommended)"

## 做法

- 后端表给每个后端声明全局槽（含义名 + 默认值）：`kokkos.restraint` 一个槽 `scale`（默认 1），`abi.tool_s` 无槽。
- `MOLINKForce::addGlobalParameter(name, default)` 依次把 Context 参数名绑到下一个槽；`MOLINKForceImpl::getDefaultParameters` 把它们交给 OpenMM，所以 `Context::setParameter/getParameter`、checkpoint 都走 OpenMM 自己的机制。
- 公共层（CUDA、Reference）每次 execute 现取 `context.getParameter`，按值传给后端（bindings 的 `globals`），作为 kernel 参数：没有设备缓冲、没有上传、没有 host 同步。
- restraint：`k_i <= 0` 仍跳过，然后 `k *= scale`。不绑定时 scale = 1，乘法精确，结果逐位不变。

## 结果

**新测试 `test_molink_globals_cuda` 83/83**（两个 CUDA 变体 native_cuda / kokkos 各一遍）：

| 节 | 内容 | 结果 |
|---|---|---|
| A | 槽表；绑满后再绑、无槽后端绑定都报错；`getParameter` 取到默认值 | 6/6 |
| B | 三方对拍（Reference CEF `lambda*0.5*k*…` / CUDA CEF / MOLINKForce），single/mixed/double × 真空/三斜 PBC；λ=0.7 默认、`setParameter` λ=2.5、λ=0 | 全过；λ=0 时能量与力恰为 0。判据同 `test_kokkos_force_cuda` |
| C | 不绑定 vs 绑定且 λ=1（mixed，DeterministicForces） | 力逐位相同，100 步轨迹逐位相同 |
| D | 动力学中第 5 步后 λ 1→3，共 10 步，与 Reference CEF 比末坐标 | MOLINKForce 1.67e-9 nm，原生 CUDA CEF 1.94e-9 nm；对照"晚一步改"1.30e-3 nm |
| E | checkpoint：λ=2.0 存档、改 0.3、读档 | λ 恢复为 2.0，力与存档时逐位相同 |

D 节怎么读：判据 tol = max(2 × 原生差, 1e-3 × 对照差) = 1.30e-6 nm，被 1e-3 × 对照差主导，所以"对照 = 1000 × tol"是构造出来的，这条检查本身信息量不大。有区分力的是三个数：MOLINKForce（1.67e-9）和原生 CEF（1.94e-9）同量级，而晚一步改参数会偏 1.30e-3，差 6 个数量级。即 `setParameter` 在下一次力评估就生效，没有滞后一步。

**回归**：`test_kokkos_force_cuda`（两个变体）83/83、`test_tool_s_cuda` 121/121、`test_m4_plan_cuda` 37/37、Reference `test_kokkos_force` 17/17、`test_plugin_load` 3/3，与上一次运行（`experiments/2026-11-02_restraint_openmm_ctx/runs/20261102T153619`）全文 0 行不同。

## 未做 / 局限

- Reference 平台带全局参数没有测：Reference 只跑了回归（不绑定，0 行不同），绑定后的 Reference 路径未运行。
- 没测每步时间（冒烟不跑 benchmark）。每次力评估多一次 `context.getParameter`（宿主 map 查找），没量。
- C ABI 模块（`abi.*`）拿不到全局参数：要传给模块得改 `abi.h`，属于契约改动，用户说"加"之前不做。
- OpenMM CUDA Graphs 下的行为没测（本插件的 kernel 参数按值传入；若整步被 graph 捕获，参数值会被固定在捕获时，需另验）。
- 路径 B 需要的 bias 表还没有。
