# 数 jax_dpa4 优化后 HLO 的融合个数（2026-11-20，181；**未完成，项目挂起**）

来由：交接 `docs/archive/handoffs/HANDOFF_2026-11-19.md` §3 第 3 条。用户 2026-11-19 问"不对啊 我们编译 jax 的时候 难道就没有核融合吗"，
上个窗口答"有 XLA 通用融合，没有 deepmd 手写 Triton kernel"，并说要数优化后 HLO 的融合个数，没数。
用户 2026-11-20："你可以  然后fulda"；随后："你收尾后 立马   把 项目挂起来 我们有 更要急项目"。

## 做了什么

1. 用 181 的 `jaxc` 重新编译 `experiments/2026-11-19_dpa4_fulda/models_hp/water2`，同时设
   `XLA_FLAGS=--xla_dump_to=… --xla_dump_hlo_as_text`。编译成功（18 s），但 **dump 目录是空的**。
   推测：`compile_options.pb` 里的 debug_options 覆盖了环境变量【未核实】。另外 water2 只有 6 个原子，不是计时用的体系。
   这次的产物已删除。
2. 改为 `make_dump_options.py`：生成与 `export_dpa4.py:264-268` 相同的 CompileOptions，只多设
   `env_option_overrides`（`xla_dump_to`、`xla_dump_hlo_as_text`），准备对 `models_hp/cubic`
   （306 原子、周期、容量 46665，即 72.2 / 14.2 ms/步计时用的体系）编译。
   **这一步没有产出**：`make_dump_options.py`（PID 1469755）跑了 1 分 49 秒还没写出 pb，原因没查
   （可能卡在 NFS 上 import jax【未核实】）。收尾时我按 PID 把它杀了，之后 jaxc 报
   "cannot read …/compile_options_dump.pb"（`jaxc_cubic.log`），整条命令退出码 2。没有编译，没有 dump。

## 结果

融合个数：**没数出来**。

## 接着做（恢复时）

- 先单独跑 `JAX_PLATFORMS=cpu openmm_dev/bin/python make_dump_options.py <out.pb> <dump_dir>`，确认能生成 pb。
  如果 `env_option_overrides` 不能这样赋值，改设 `opts.executable_build_options.debug_options.xla_dump_to`。
- 再用 `experiments/2026-11-19_jax_probe_openmm/build/jaxc` 编译 `models_hp/cubic/model.mlir`。
- 在 `*after_optimizations.txt` 里数 `fusion` 计算的个数，并按 kind（kLoop / kInput / kOutput / kCustom）分类；
  另外看有没有 cuBLAS gemm 的 custom-call。181 是 sm_75；fulda（sm_120）上的结果可能不同，要的话另算。
- 用户 2026-11-20 说的"然后fulda"（交接 §3 第 4 条：DPA4 经 MOLINK 在 fulda 上端到端跑）**没开始**。
