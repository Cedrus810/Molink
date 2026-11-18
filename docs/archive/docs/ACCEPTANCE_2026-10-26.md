# MOLINK 验收记录（2026-10-26）

> **已封存(2026-11-16,用户"你清理清理 我叫你清理文档")。不读、不当现状;见 `docs/archive/README.md`。**

结论：**整体验收不通过。现有正向单测与 demo 通过，但反例证明已实现工具链仍有契约阻塞；G0/G1 均不具备签收条件。**

工作区：`/home/ruigengji/molink`。依据：施工计划的 Phase 0/1 出口、ARCH 的 same-step 与 buffer ownership 契约、README 与交接文档的已完成声明。本次为检查与证据交付，没有实施功能修复。新增证据位于 `runs/acceptance-20261026/`。

## 已复验的通过项与边界

| 检查 | 本次结果 | 能证明的范围 |
|---|---|---|
| `unittest discover -s tests -v` | 48/48，通过，106.112 秒，无 skip | 现有测试覆盖内的 Python、ctypes 与锚点行为；不能排除下列反例 |
| `bash demos/demo.sh`（PATH 指向 openmm_dev） | 退出码 0，含非法 previous_step 反例 | manifest → IR → legality → plan → dry-run 正向通路 |
| 从当前 CPU C++ 源码重新编译到 `/tmp` | 退出码 0，编译器无警告 | 排除只检查旧 `.so` 的情况；新编译库上复现 F1/F3 |
| descriptor MLP | numpy / torch / FD 测试通过 | CPU 解析锚点，不等于 native CUDA MLP 或 G2 |
| AOTI 现有产物 C++ 加载 | 退出码 0，输出 `3.921601581958689` | 无 Python 解释器的标量能量推理；`ldd` 仍含 LibTorch。未重做导出、未验证 AOT 力 |
| water_1k 同种子重建两次 | 四文件 SHA256 全部一致 | 当前环境、当前日期、1k 规模的重复生成；不外推到跨版本/跨机器/三个规模 |
| M/A/A2 Reference 短程 | 均退出 0；分别运行 20/20/5 步 | 实际通路存活；短程、无平衡与重复统计，不用于性能比较 |

日志：`unittest.log`、`demo.log`、`aoti.log`、`aoti-ldd.log`、`workload-check.log`；机器可读记录见 `probe-results.json`、`workload-results.json`、`environment-results.json`。

## 已实测的阻塞问题

### F1 [P1] CPU ABI 接受不足长及只读的输出缓冲区

位置：`sdk/examples/tool_s/tool_s_cpu.cpp:86`，以及写回循环 `:130`。

`forces_s` 只保存指针，没有检查 `nbytes` 或写权限；`energy_s` 同样缺少检查。反例为两个原子提供完整 positions/ref，但将 force slot 声明为仅 1 个 float：bind/enqueue 均返回 0，随后实际写出 6 个 float。将 force slot 设为 READ 也返回 0。

复现使用足够大的真实底层分配，仅缩小 ABI 所见长度；观察到的是越过声明边界的写入，不依靠进程内存崩溃。实际调用者按声明分配时存在内存破坏风险。

修复验收：bind 必须在任何执行前检查大小、元素对齐、location、access、空指针与重复 slot；失败后不得保留可执行的半绑定状态。用保护区确认无越界写。

### F2 [P1] CLI 忽略 legality 错误，照常输出成功计划

位置：`molink/cli.py:115`。

将示例的 evaluate 与 forces 两个 stage 都声明为 `forces_s` 写者。manifest 本身有效；legality 明确打印 `FAILED` 与 `G2.multi-writer`，CLI 仍打印 `build OK`、写出 plan.json，并返回 0。`cmd_build` 缺少 `if not rep.ok: return ...` 的出口。

修复验收：任何 legality error 都返回非零，且不新建/覆盖有效计划；warning / opaque 降级应按明确规则处理。

### F3 [P1] CPU enqueue 后保留外部指针，违反 B1 生命周期

位置：`sdk/examples/tool_s/tool_s_cpu.cpp:119` 到 `:132`；同文件 `:74` 的注释承诺 enqueue 后清空，但未实现。

成功 bind/enqueue 后，不重新 bind，修改原 positions 再 enqueue：第二次仍返回 0，能量从 4550 变为 4700，证明仍使用旧绑定地址。调用者在首个 enqueue 后释放或复用内存时将读写失效地址。

修复验收：每次 enqueue 消耗一次有效绑定；完成或失败后清理所有临时外部指针，未重绑的下一次调用返回契约错误。

### F4 [P1] manifest 校验将无效物理声明当成已声明

位置：`molink/manifest.py:168`、`:241`；schema 的 `time_policy` / `update_interval_steps` 约束未被执行。

分别把示例改为 `time_policy=null`、`update_interval_steps=0`，均得到 `ok=True`；把七项 side_effects 的值全部改为 null，也得到 `ok=True, opaque_required=False`。当前只查 key 存在，不能证明 same-step 或副作用契约有效。

修复验收：无效类型/值应报错或按明确规则降 opaque；schema 与 Python 验证行为一致。特别是未知物理时间语义不能静默接受。

### F5 [P1] legality 不拒绝写 OpenMM 只读坐标

位置：`molink/legality.py:61` 起的图级检查。

构造 `owner=openmm` 的 positions buffer，并用完整 tool_s manifest（positions 声明为 READ）验证一个把 positions 列为 outputs 的 task：结果 `legality: OK`。当前检查仅确认 buffer 存在与多写者关系，未比对 task 读写集与 manifest access / owner。

修复验收：违反 access/ownership 的任务必须在构建前拒绝；共享 buffer 描述不兼容不能采用“先到者覆盖定义”。

### F6 [P1] plan validator 放行 stream 顺序导致的死锁

位置：`molink/scheduler.py:170`。

原始图仅有 `a→b` 与 `x→y`，无环。计划 stream0=`[b,x]`、stream1=`[y,a]`，并为两条图边提供完整 event。`validate_plan` 返回空问题列表；`replay` 却抛出 `CycleError: replay stalled: event deadlock in plan`。逐边检查漏掉了 stream FIFO 加 event 后形成的 `b→x→y→a→b` 环。

修复验收：将流内相邻顺序与 event wait 合成实际执行依赖图，验证整体无环；校验器拒绝所有 replay 必然死锁的计划。

### F7 [P1] workload 的初始水几何违背自身约束

位置：`bench/workloads/generate.py:73`，以及未做位置约束投影的 state 输出 `:94`。

当前 H 位移为 `(±0.09572, 0.07587, 0)` nm，而 0.09572 应为 O–H 总长度。现存 `state.xml` 的 O–H 实际长度为 `0.12214161985171147` nm，System 要求 `0.09572` nm，相对误差约 **27.603%**。该错误同时存在于生成源码与已存 workload。重建逐位一致并不等于物理输入正确。

修复验收：按长度和角度构造几何、应用位置/速度约束、验证所有距离与有限 E/F，再存新版本 workload。保留旧数据来源；修正后重跑基线。当前 harness 只调用一次 getEnergy 预热，不能把初始约束修正瞬态当成已平衡性能样本。

## 已确认尚未实现的 GPU / 插件交付

这些项目与上述已实现部分的反例分开计数，不能写成已通过。

- CUDA Tool S 只写 `energy_block_d[i]`，没有归约并写入绑定的 `energy_d`（`tool_s_cuda.cu:137`）。因此不是只差 GPU 数值复验，源码本身尚未完成能量输出。
- `wait` 参数未消费，`cudaStreamSynchronize(cs)` 不能等待其它生产者 stream 的传入 events（同文件 `:126`）。bind 的 ref D2D 拷贝使用默认流，和 enqueue 的外部流之间也没有显式依赖。
- CUDA destroy 会 `cudaFree(s->energy_d)`，而该地址来自 bind、不是本实现的分配；需要明确输出所有权与释放责任（同文件 `:77` / `:100`）。以上为静态源码证据，未声称运行过 GPU 反例。
- OpenMM adapter 的 initialize / compute 仍为 TODO，compute 固定返回 0；缺 Reference/CUDA kernels、物理力合并与完整集成。
- B/C/D/E runner 均为 NotImplementedError；G0 的 M/A/B GPU timeline、模块边界归因和 ≥2 组合阈值没有证据。
- G1 仍缺真实插件通路、FP64 协议、NVE 对照与 A/C 消融；现有 CPU ctypes 使用 float32 输入/力、1e-6 力容差，不等于施工计划中的 FP64 <1e-8 物理 gate。

## 当前环境与文档漂移

本次实际 Python=3.12.13，OpenMM=8.5.2；可枚举 Reference/CPU/**CUDA** 三个平台，`nsys --version` 可执行；但是 `nvidia-smi` 返回 9，无法与驱动通信，未取得可用 GPU。`env/locks.md` 中“无 CUDA 平台 / 无 nsys / 无 nvidia-smi”的旧描述不再适用于本次 runtime。平台可枚举不能等同 CUDA Context 可运行。

未安装/升级包，未切换其它 conda 环境，未投 PBS。本次没有 GPU timing 或 GPU 科学结论。

## 复验与下一道门

```bash
cd /home/ruigengji/molink
PYTHONPATH=. /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m unittest discover -s tests -v
PYTHONPATH=. /home/ruigengji/miniforge3/envs/openmm_dev/bin/python runs/acceptance-20261026/probes.py
```

`probes.py` 用来观察当前缺陷，输出 JSON；退出码 0 表示复现脚本执行完成，不表示产品验收通过。对照具体 observation 字段判断修复是否生效。

建议顺序：先补 F1–F6 的拒绝与生命周期契约，修 F7 并生成带来源的新 workload，再完成 CUDA 能量 / ownership / event 路径；随后在可用 GPU 上执行 T7 并形成 G0 结论。插件物理 gate 独立验收，不用 smoke 或编译成功代替。

短程结果见 `runs/acceptance-20261026/{M,A,A2}/result.json` 与 `steps.csv`，日志为 `smoke.log`，汇总为 `smoke-results.json`。吞吐分别为约 17.8 / 13.4 / 4.6 steps/s；样本短、chunk 数不同且存在初始构型问题，不能与历史数字作加速/退化比较，也不能据此归因“插件税”。

`provenance.json` 记录本次审查后源码、模型、原 workload 与日志的 SHA256，作为无 git revision 情况下的快照标识；它不是对历史文件身份的追溯证明。
