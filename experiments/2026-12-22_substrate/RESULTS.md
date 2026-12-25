# 诊断、计时、联合恢复、System 补丁、显存检查（F1–F5）— 2026-12-22

设计稿：`docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md`。用户 12-22："不着急 跑全量。。。 你后台慢慢跑你的全量 前面继续往下加功能"。§6 的待定项由本窗口按设计稿的建议做。

**结论：F1–F5 做完，E1–E4 通过；E5 一半：关着时无开销，读数对长模块准（1–3%），对 30 µs 的短模块偏大 11%。**

| 验收 | 结果 | 证据 |
|---|---|---|
| E1 补丁正确、不静默跳过 | 区域外的键项能量逐位不变；非键去掉的正好是区域内原子对（对照手算，相对 1e-9）；遇到不会处理的力、已有的非零 exception、力组冲突都报错，且 System 不变 | `tests/test_system_patch.py` |
| E2 替换力要模块自己声明 | 清单没写 `physics.displaces` 的模块被 HamiltonianIR 拒绝（HI-PLG-003）；合法的写进 `system_patch.json` 和续跑身份，补丁变了拒绝续跑 | 同上 |
| E3 多副本联合恢复 | 4 个副本，200 步时第 3 号写到一半失败：指针仍在 100 步；续跑到 400 与不中断的运行逐位相同。缺文件、截断、换错文件都拒绝且目录不变 | `tests/runtime/test_ensemble_checkpoint.py` |
| E4 `molink doctor` | 缺环境变量、缺本卡架构、AVX-512、装不上、装了就崩、不存在：都退出码 1 并给修复办法 | `tests/test_doctor.py` |
| E5 分模块计时 | 见下 | `f2/` |

## 分模块计时（E5）

- 关着：与旧插件无差别（5090，两个 pair_mlp 2448 原子：0.7336 对 0.7335、并发 0.6737 对 0.6739 ms/步，`f2/base_5090.txt`）。
- 开着：每步多 0.9%（串行）到 2.7%（并发）。力逐位相同。
- 与 nsys 对照（2080 Ti，中位数，`f2/nsys_2080ti.txt`）：110.1 / 107.1 µs、1411.7 / 1391.8 µs、33.9 / 30.6 µs。计时比 kernel 跨度固定多约 3 µs。

## 端到端（180，2080 Ti）

`e2e.py`：doctor → 带补丁、计时、显存检查的 `molink run`（100 步中断，续到 200）→ 3 个 CUDA 副本联合恢复，全部通过。续跑与连续跑的能量最大差 2.0e-5 kJ/mol；副本恢复后的状态与保存时逐字节相同，之后坐标最大差 1.2e-7 nm（Verlet）。host-b 上只做了计时，端到端没跑，因为当时 GPU 被别的作业占着。

## 续跑为什么不一定逐位

端到端验收时发现：两个 pair_mlp 加 Langevin，从 checkpoint 续跑几十步后与连续跑分开（180，2080 Ti）。

- 装载后的状态与保存时相同，两边的内部原子次序也相同。
- 连续跑在 +42 步重排了一次原子，续跑的那份到 +139 步才重排；速度从 +43 步起不同（`resume_order.py`）。
- 分叉那一步的速度差是每步随机力的 1.31–1.35 倍（两组独立随机力应为 1.41）：同一串随机数分给了不同的原子（`resume_step2.py`）。两条轨迹都有效，只是不同。
- 不用 checkpoint 的两次运行 170 步完全一致。用 Verlet 时只有单精度舍入：100 步内坐标差不超过 2e-7 nm。
- 12-16 的旧构建结果逐字相同，不是这次改出来的。
- 没查清的：两边重排时机为什么不同。插件里没有触发重排的代码；纯 OpenMM 的三个对照（自由粒子、LJ、聚拢的粒子）没有重现。

所以续跑的判据用 Verlet 加舍入上限，或者比较统计量，不要求 Langevin 轨迹逐位相同。试过把共享边表按 (i, j) 排序，对这两种情形都没有作用，已撤掉。

## 用法

- `molink doctor --compose spec.yaml [--check-nfs]`；`scripts/build_all.sh <tag> [目标...]`，产物记进 `build/build_manifest.json`。
- 计时：`module_graph` 实例或组合配置 `execution` 里写 `profiling: true`；`molink run` 结束写 `timings.json`，脚本里用 `molink.forces.timings.collect(context)`。
- 联合恢复：`molink/runtime/ensemble.py` 文件头有单进程、多进程两种写法。H-DEX 没有接。
- 补丁：组合配置的 `system_patches`，或 `molink.system_patch.apply_patches(system, patches)`。
- 显存：组合配置的 `execution.gpu_memory`；`run.json` 的 `gpu_memory.process_mb` 是实测用量。

## 与设计稿不同

- 替换关系写在清单 `physics.displaces`，不另设 `role: "replacement"`；准入声明沿用已有的 `displaces_terms`。
- 身份逐字段比对，不存 `identity_sha256`（全局 CLAUDE.md §3 不许加的东西里有"用 hash 判断续跑"）。
- 没有 `pjrt_fraction`、`kc_arena_max_mb`：我们的 PJRT 客户端已固定不预占显存，KERNELCRAFT 的中间缓冲已能打包。
- `SegmentRunner` 不写 `timings.json`，只有 `molink run` 写。

## 构建与测试

新构建 tag `20261222f`：插件、jax_mlp、edge_builder、kc_module，KERNELCRAFT 四种架构（sm_75 / 86 / 89 / 120；86、89 没有卡可测）。测试：MOLINK 361、HamiltonianIR 305、KERNELCRAFT 471（2 skipped，新库，180）。日志在 `tests/`、`kc/`。
