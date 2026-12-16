# 模块生命周期与多 Context 隔离：P1.1（2026-12-16）

用户 2026-12-16："自己顺着补代码去"（底座计划 P1.1）。

## 问题

- KERNELCRAFT 模块的设备守卫标志全进程只有一份（12-09 起）。同一进程里任何一个模块实例出错，所有实例的力评估和提交前检查都报错。
- `molink.runtime.commit_checks` 没有作用域，一个 runner 会跑全进程所有模块的检查。
- 修复前的对照（旧模块，`k01_20261216T094751/`）：A 注入设备错误之后，B 的每次力评估都报同一个错误。
  下一个 case 新建的 B，在 `setVelocitiesToTemperature` 时也直接报错。

## 改动

- `kernels/kc_runtime.cu`、`kernels/common.cuh`（备份 `.bak_20261216`）：
  - 守卫标志指针改成按线程存（`thread_local`）；
  - 新增 `kc_err_alloc_mapped(&dev)`（每个实例一份映射 pinned int）和 `kc_set_err_target(dev)`；
  - 没指定目标时，仍按旧行为懒分配（`libkernelcraft_v0` 的 `kc_sync` 路径不变）。
- `molink_module/kc_molink_module.cu`（备份 `.bak_20261216`）：
  - 每个实例有自己的标志，create 和每次 enqueue 发射前都指向它；destroy 时释放；
  - 读 config 里可选的 `"tag"`；
  - 新导出 `molink_kc_check_device_error_tag(tag, msg, n)`，旧的 `molink_kc_check_device_error` 等于不限 tag。
  - 删掉"无活实例时清零进程级标志"的逻辑，已经不需要。
- **另修一个 bug**：create 失败的路径原来是先 `delete m`、再拼错误说明，说明里引用了已释放的 m（全局参数名、n、pbc），
  宿主拿到乱码（实测 `'utf-8' codec can't decode byte 0x9f`）。改为 `failDel`：先记原因，再释放，同时释放已分配的标志。共改 14 处。
- `molink/runtime/commit_checks.py`（备份 `.bak_20261216`）：
  - `register(key, fn, scope=None)`、`run(scopes=None)`、`scopes_of(context)`；
  - `scopes_of` 从 Context 的 System 收集 MOLINKForce 各模块 config 的 tag；拿不到 molinkforce 时返回 None，即跑全部检查，不会漏查。
- `compiler/kernelcraft/runtime/force_region.py`（备份 `.bak_20261216`）：`register_commit_check(module, tag=None)`。
  给了 tag 且模块有 `_tag` 函数时，只查这个 tag，检查的作用域也是这个 tag。
- `molink/forces/entries/kernelcraft_region.py`：每次 build 生成 `kcr-<12 位>` 的 tag，写进 config 并据此登记检查。
- `SegmentRunner`、`molink run`：调用 `commit_checks.run(scopes_of(context))`。作用域每个 runner 或每次调用只算一次。

## 验证

**双 Context**（`two_contexts.py`、`run_k01.sh`，kasuga01，`k01_20261216T095102/`）

8 粒子链，A、B 两个 Context 同一进程交错运行，各有一个 KERNELCRAFT 实例：
cv_bias distance，at 绑全局参数；cv_table_bias angle，带运行期表。

| 情形 | A | B（每段对 oracle；中途改 at、换表） |
|---|---|---|
| deverr：A 的计划里 cv_bias 的 n 8 → 5 | 每次力评估报 `device guard flag set`；A 的提交前检查报错 | 三段全 PASS；B 的提交前检查都是 ok |
| initfail：A 的计划绑定了未声明的全局参数 | 建 Context 失败，说明可读：`…: plan binds global parameter …` | 三段全 PASS |
| destroy：A 跑一段后销毁 | 正常，然后销毁 | 三段全 PASS |

**回归**

- MOLINK **293 passed**（`tests_molink.txt`），新增 `test_scoped_checks_only_run_for_their_context`。
- KERNELCRAFT **449 passed**、2 skipped（`tests_kc.txt`）。
- GPU 端到端（kasuga01）：
  - 入口 `kernelcraft_region`（`experiments/2026-12-16_kc_molink_entry/k01_20261216T095426/`）：对 oracle PASS，`molink run` 续跑正常；
  - 本地 MetaD（`experiments/2026-12-16_kc_local_metad/k01_20261216T095442/`）：PASS，续跑逐字节相同。

## 没做 / 边界

- jax_mlp 的溢出检查 `molink_jax_mlp_check_overflow` 仍是进程级的，登记时没有作用域，会一直跑。
- `local_methods.take()` 取走全部已登记的方法：在 Python 里一个进程建多个 Context 时，要在每次 attach 之后各自 take。
  `molink run` 每个进程只 attach 一次，不受影响。
- 守卫标志改动后，fulda（sm_120）上没有重跑。
- 每实例标志对正常路径开销的影响没有测（每次 enqueue 多一次主机端的指针赋值）。
