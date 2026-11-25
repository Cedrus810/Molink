# M-D 第二段：代码基础 D1–D6（2026-11-22，kasuga 窗口；测试 180 RTX 2080 Ti，模块构建 181 只用 CPU）

施工计划 `docs/PLAN_2026-11-22_MD2_FOUNDATION.md`（用户 2026-11-22 对"按这个计划从 D1 开工吗？"答"可以"）。
上位设计 `docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md` §8。没有做任何 openmm-ES 的具体 CV 算子（等 PTP1B 的 CV 清单）。

## 0. 改了什么

改动前的源文件快照在 `src_before/`（不做 git 操作，对照改动用它；`runtime/trace.py` 是按原文还原的两行）。

| 文件（`compiler/kernelcraft/` 下） | 步 | 改动 |
|---|---|---|
| `api/operators_registry.py` | D1–D3 | 每项加 `fusion`（batch / elementwise / global_boundary）、`bindable`、`cost`（族、规模量）、`oracle`、`shared_terms`；派生函数 `batch_types()` 等；`register_operator` / `unregister_operator`（登记时字段检查，不拦运行）；不声明效应 = 黑盒（`effects = ("Opaque",)`，只允许 force_provider）；domain 列表改为引用 IR 层 `ir/nodes.DOMAINS` |
| `analysis/fusion.py` | D1、D2 | 三个类型集合改为由注册表派生（模块属性 PEP 562 每次现算）；FL-5 黑盒边界（KC-F005）；候选在黑盒处切开；有黑盒时计划里加 `opaque` 一节 |
| `analysis/cost.py` | D1、D4 | 按注册表成本族分派（`FAMILIES`），不再写类型名；`region_fixed`、`predict_region`、`choose_backend`（KERNELCRAFT 融合 / 不融合 / 调用方给的备选后端三方比较） |
| `analysis/cse.py`（新） | D3 | 共享项识别与报告：point / pair / pair_switch / msd，键是语义参数 tuple（不用 hash），口径对齐 openmm-ES CVGraph 计划报告 |
| `analysis/calib_cache.py`（新） | D6 | 自动标定 + 缓存，身份（GPU 名、SM 数、计算能力、驱动版本、ABI）逐字段比对 |
| `runtime/force_region.py` | D1–D5 | 可绑定参数读注册表 + 后端布局；`run()` 拆成常驻实例 `Prepared`（行为不变）；计划解释里按需加 `opaque` / `cse` / `backend_choice`；`export(alternatives=, module_overhead_us=)`；模块计划文件可选 `explain` 段 |
| `runtime/region_bench.py`（新） | D4、D5 | `time_region`、空力区域 `empty_region` / `calibrate_region`；`calibration_error` / `needs_benchmark` / `decide`（信息不够就自跑并报告） |
| `runtime/executor.py`、`runtime/trace.py` | D1 | 力块类型改为注册表派生 |
| `backends/cuda/binding_table.py` | D1 | `DBL_LAYOUT`（可绑定参数在发射记录里的位置，从 force_region 移来） |
| `operators/oracle/__init__.py` | D1 | 登记算子回退到它自带的 oracle |
| `molink_module/kc_molink_module.cu` | D5 | 读计划末尾可选的 `explain` 段，create 时打印到 stderr（旧计划、旧模块都兼容） |
| `tests/frontend/test_register_operator.py`、`tests/fusion/test_opaque.py`、`test_cse.py`、`test_backend_choice.py`、`test_calib_cache.py`（新） | D1–D6 | 共 40 项 |

构建：`build/kc_module-d5/libkernelcraft_module.so`（181，openmm_dev 的 nvcc 与 conda 编译器，75;86;89;120，同 `kc_module-dev` 的配置）。第一段在用的 `build/kc_module-dev` 没动。

## 1. 不改行为的证据（D1 起每一步都做）

`baseline_dump.py`：7 个 spec（`cv_md_system` 8+8 / 2+0 / 0+3，成本测试的 K2 / K8+4 / 15 小 + 1 大 / 单个大 contact）× `fusion.propose`、`cost.select`、
`predict_plan`、`force_region.export`（融合开关 × 有无常数表 × 有无全局参数绑定），加上派生类型集合，共 78 个 JSON。改动前在 `baseline_before/`。

| 之后 | 结果 |
|---|---|
| D1、D2 | 78 个文件与改动前**逐字节相同**（`diff -r`） |
| D3–D6 | 16 个文件多了 `explain.cse`（这两组 spec 本来就有重复的 pair：`cv_md_8_8` 的 contact 组互相重叠，pair 请求 72 / 唯一 65）；`compare_strip.py` 去掉 `explain.cse` 后 78 个文件**全部相同** |

KERNELCRAFT 测试（`run_tests_180.sh`，180，ABI 11 库）：改动前 300 passed / 2 skipped（05:07，早于第一次改文件 05:09）；D6 后 **340 passed / 2 skipped**（新加 40 项）。

## 2. 各步冒烟

| 步 | 冒烟 | 结果 |
|---|---|---|
| D1 | 基线 + 测试 | 见 §1；`register_operator` 登记的 batch 算子立即进入派生集合，撤销后消失 |
| D2 | `test_opaque.py` | 黑盒把 distance 批切成两段（[cvd0, cvd1]、[cvd2, cvd3]）；跨黑盒的组被 FL-5（KC-F005）拒绝；`cost.select` 的子组不跨黑盒；计划里写明"未声明效应……没有参与融合" |
| D3 | `test_cse.py` | 手算用例：pair 请求 11 / 唯一 7、pair_switch 8 / 6、point 6 / 4，与报告一致；开关函数参数不同时 pair_switch 不共用；无重复时不出 `cse` 键 |
| D4 | `run_d4_180.sh` → `d4_20261122T052420/` | 见下表 |
| D5 | `run_d5_180.sh` → `d5_*/` | 见下文 |
| D6 | `d6_smoke.py`（180、181，共用 `d6_cache/`） | 180（驱动 615.71.09）：第一次标定 1.0 s，第二次读缓存；181（驱动 580.196.07）：没有这台机器的缓存 → 自动标定 1.7 s，第二次读缓存。两台各一个文件 |

### D4：同一个量的预测与实测（180，2080 Ti）

量：一份力区域计划经 `kc_exec_forces` 背靠背发射的 µs/次（N = 23558 = DHFR 尺寸，随机坐标；K/2 distance + K/2 个 3×3 contact）。
预测 = `predict_region` + 空区域标定；实测 = `time_region`（5 轮 × 2000 次的中位数）。都不含 abi.module 的 gather / scatter 与转换（在模块里）。
标定：空区域 N = 23558 时 3.93 µs；kernel 常数 0.6 s、空区域 0.4 s。

| K | 计划 | 发射 / kernel | 预测 µs | 实测 µs | 相对误差 |
|---|---|---|---|---|---|
| 2 | 不融合 | 4 / 7 | 21.4 | 33.4（5 轮 22.9–33.7） | −36 % |
| 2 | 融合 | 4 / 4 | 17.5 | 18.9 | −8 % |
| 8 | 不融合 | 10 / 22 | 74.0 | 82.9 | −11 % |
| 8 | 融合 | 4 / 4 | 17.5 | 19.3 | −9 % |
| 32 | 不融合 | 34 / 82 | 284.2 | 323.5 | −12 % |
| 32 | 融合 | 4 / 4 | 17.5 | 20.0 | −12 % |

读法：模型系统性偏低 8–12 %；K = 2 不融合那一行 5 轮之间差很多（22.9–33.7），不稳定，没查原因。
"2 个 CV 选 OpenMM 原生、32 个选融合"的方向检验只在 `test_backend_choice.py` 里用假定常数做了逻辑检验；实测验证见 §5（180；用户 2026-11-22："啊验证对错是 180 不是fulda啊"、"那就直接做"）。

### D5：信息不够就自跑（180）

K = 32，备选 `openmm_native` 给定 391 µs（M-D 第 3 步 5090 的实测量级，这里只当给定值），模块常数 4.4 µs。

| 情形 | 结果 |
|---|---|
| A：常数表完整（D4 的标定） | 按模型选 `kernelcraft:fused`（预测 21.9 / 288.6 / 391），不触发自跑，决策 0.18 s |
| B：去掉空区域标定 | 触发自跑（原因"region_fixed(没有空区域标定)"）；实测 fused 33.5、unfused 327.2（各含 4.4），备选标"给定，未实测"；选 `kernelcraft:fused`，决策 0.97 s |
| C：B 的计划（带 explain 段）进真 OpenMM（DHFR，mixed） | 新模块 `kc_module-d5` create 时 stderr 打印 5 行说明；旧模块 `kc_module-dev` 读同一份计划照常建立、不打印；两者能量逐位相同（400.176240086）。PASS |

观察（没查原因）：B 的自跑实测（fused 去掉 4.4 后约 29 µs）比 D4 的长计时（20.0 µs）高。自跑每份计划只预热 20 次、跑 3 轮，GPU 频率可能还没升上来【推断】。

## 3. 坑

- **180 读 NFS 有延迟**：我在 181 上改完文件，180 上过几十秒到几分钟才看到新内容。期间跑的测试用的是旧文件，报错行号对得上旧文件（D1 两次、D2 一次）。之后每次在 180 上跑之前，先用 `until grep -q <新内容>` 等它看到。
- 181 上的 nvcc（openmm_dev，CUDA 12.9）不认系统 gcc（> 14），要用 env 里的 `x86_64-conda-linux-gnu-c++`（`kc_module-dev` 的 CMakeCache 里就是这么配的）。
- 同为 2080 Ti，181 的空区域固定开销是 15.9 µs，180 是 3.7 µs。181 当时 CPU 负载约 30，我推测是宿主端发射变慢【推断，没核实】。所以标定必须按机器做（D6）。

## 4. 没做

- CSE 的 lowering（kernel 里真正共用计算）：跟第一个具体算子一起做（计划 §3）。
- 自跑计时的预热改成按时间（见 D5 观察）：没改。

## 5. D4 实测验证（180，真 OpenMM；用户 2026-11-22："啊验证对错是 180 不是fulda啊"、"那就直接做"）

`d4_verify.py` / `run_d4_verify_180.sh` → `d4v_20261122T054433/`（05:44–05:46，exit 0）。DHFR mixed，LangevinMiddle 2 fs；10 轮 × 2000 步，预热 500，
每轮打乱顺序，与 base 配对，95% bootstrap 区间。模块 `build/kc_module-d5`，插件 `mb-20261120T163052`，标定读 180 的 `d6_cache`（D6 写的）。

- 量：每步附加 µs（与 base 之差）。base 中位数 280.0 µs/步。
- 模块固定开销按本机实测定：空计划 kc0 +11.6 µs [11.0, 12.1]，减去空区域标定 3.66 µs → module_overhead = 7.89 µs（gather / scatter、转换、模块发射）。
  K = 0 是拟合点；K = 2 / 8 / 32 的 KERNELCRAFT 预测 = predict_region + 3.66 + 7.89，是真预测。
- 计时前核对：kc0 能量恰为 0；6 项 KERNELCRAFT 与 OpenMM 原生的 group-1 能量差都在一阶舍入上界的 2 倍以内。

| K | KERNELCRAFT 不融合：预测 / 实测 | KERNELCRAFT 融合：预测 / 实测 | OpenMM 原生实测 | choose_backend 选 | 实测最快 |
|---|---|---|---|---|---|
| 2 | 37.1 / 31.6 [31.1, 32.1]（+18 %） | 26.3 / 27.1 [26.6, 27.5]（−3 %） | 23.9 | openmm_native | openmm_native |
| 8 | 113.1 / 92.8 [92.4, 93.2]（+22 %） | 27.0 / 31.1 [30.5, 31.8]（−13 %） | 122.0 | kernelcraft:fused | kernelcraft:fused |
| 32 | 456.8 / 387.1 [386.2, 388.1]（+18 %） | 36.3 / 35.7 [35.2, 36.2]（+2 %） | 556.2 | kernelcraft:fused | kernelcraft:fused |

结论：三个 K 上 choose_backend 的选择都与实测最快一致（ALL AGREE）。方向与 M-D 第一段在 5090 上的实测相同：2 个 CV 时 OpenMM 原生更便宜，8 / 32 个时融合最快。

读法与保留：
- 融合计划的预测误差 −13 % 到 +2 %；不融合计划在 Context 里预测**偏高** 18–22 %（D4 的单独计时里是偏低 11–12 %）。可能是 Context 里 KERNELCRAFT 的小 kernel 与 OpenMM 自己的 kernel 发射重叠【推断，没查】。
- K = 2 时 OpenMM 原生（23.9）比融合（27.1）只快约 12 %，和模型误差同量级。这种接近的情形正是 D5 设计要自跑实测的场合；这里备选用的是实测值，所以选对了。
- 只在 2080 Ti 上验证；这里备选的 OpenMM 原生成本是实测值传入的。D5 在 OpenMM 里自动实测见 §6。

## 6. D5 补全：自跑时三个候选都在 OpenMM 里实测（180；用户 2026-11-22 对"要我把 D5 里自动测 OpenMM 原生成本的入口接上吗？"答"可以"）

新增 `compiler/kernelcraft/runtime/openmm_bench.py`（`OpenMMHarness`：给定 System 构造函数、坐标、盒、模块路径；`kernelcraft_forces` 把计划挂成 MOLINKForce，
`step_costs` 在同一组 Context 里测与 base 配对的每步附加 µs）。`region_bench.decide(harness=…, alternative_forces={名字: 构造 Force 的函数})`：
触发自跑时 KERNELCRAFT 融合 / 不融合（经模块）与备选后端都在 OpenMM 里测，比的是同一个量；报告标"OpenMM 实测"，explain 行写"per step in OpenMM"。
没给 harness 时仍是原来的 kc_exec_forces 计时 + 模块常数。单元测试用假 harness 测分支（2 项，无 GPU）。

冒烟 `d5b_smoke.py` / `run_d5b_180.sh` → `d5b_20261122T100942/`（exit 0）：DHFR，force_benchmark，每个 K 3 轮 × 500 步。

| K | 自跑实测 µs/步：融合 / 不融合 / OpenMM 原生 | 选中 | §5 长计时的实测最快 | 自跑耗时 |
|---|---|---|---|---|
| 2 | 26.2 / 30.7 / 21.6 | openmm_native | openmm_native | 3.8 s |
| 8 | 32.3 / 94.7 / 123.5 | kernelcraft:fused | kernelcraft:fused | 4.3 s |
| 32 | 38.8 / 383.2 / 556.0 | kernelcraft:fused | kernelcraft:fused | 6.1 s |

三个 K 都一致（ALL AGREE）；短跑读数和 §5 的长计时（10 轮 × 2000 步）差几个 µs 以内。
测试 342 passed / 2 skipped；基线比对同 §1（去掉 `explain.cse` 后 78 个文件相同）。

注：explain 里的"predicted us"没有加模块常数（这次调用没传 module_overhead_us），所以比实测低；选择以实测为准。
