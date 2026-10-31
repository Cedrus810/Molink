# M2 验证准备（2026-10-30）

**状态：入口与离线检查已补；M2 插件尚未编译、运行，尚未验收。**
本轮沿用“节点忙，先别跑”的限制，没有执行 host/CUDA 构建或动力学。
M1 的 83/83 仅是抽公共层之前的搬迁证据，全部原样保留。

## 本轮改动

- `test_plugin_load` 按 CMake 注入的绝对路径装载本次构建的 Reference 插件，
  不再依赖 `./build`，也不扫描其他项目或环境中的同名插件。原数值断言与容差保留。
- 历史 `adapters/openmm_plugin` 的 CMake 和 Python loader 明确报错并指向正式实现；
  C++ 骨架保留。新插件目前只有 C++ API，Python Force 包装尚未实现。
- `env.sh` 的 `PROJECT_ROOT` 改为合并目录；host CMake 的 `cuda_plugin` 目标支持
  显式 `KOKKOS_CUDA_DIR`，不再无视调用方传入的依赖前缀。
- `run_m2.sh` 每次创建新的结果和构建目录，限制默认编译并行度为 2，
  CUDA 模式在构建前和运行前检查所选卡无计算进程且利用率为 0。
  查询失败即退出。按 GPU UUID 固定运行设备；本轮基线拒绝 primary-context shim。
- `compare_logs.py` 检查完整成功结尾、逐条 PASS、测试分组/名称/顺序和条数，
  CUDA 固定要求 83 条。仅归一化改名与已知数值诊断后缀，不比较误差数值；
  数值是否合格仍由原 C++ 测试及其原容差判断，原始日志保留。

## 节点空闲后执行

当前不执行；届时先确认节点负载。脚本不安装任何包，不写冻结原项目或生产环境。
不带模式只显示用法，不激活环境、不构建、不创建运行目录。

```bash
bash experiments/2026-10-30_M2_validation/run_m2.sh
# 节点空闲后先 Reference，再 CUDA；上一项失败则停下修复。
bash experiments/2026-10-30_M2_validation/run_m2.sh host
M2_GPU=0 bash experiments/2026-10-30_M2_validation/run_m2.sh cuda
```

默认 Kokkos 依赖只读使用冻结项目的 `third_party/kokkos-install-host` 和
`third_party/kokkos-install-cuda-sm75`；可通过 `KOKKOS_HOST_DIR` / `KOKKOS_CUDA_DIR`
覆盖。换卡必须选择匹配架构的安装前缀。`M2_JOBS` 控制编译并行数。
默认固定 `OMP_NUM_THREADS=2`，用于正确性验证，不作性能测量。

每次输出到本目录 `runs/host.XXXXXXXX` 或 `runs/cuda.XXXXXXXX`，构建到
`projects/openmm-kokkos/build/m2-<同一标识>`。保存配置、构建、测试日志、比较结果、
路径与依赖前缀、退出码；CUDA 另存设备信息。失败时检查该目录，重试新建目录。
禁止直接复跑 `run_m1.sh` 验证 M2，否则会覆盖 M1 证据。

## 已知基线缺口与验收范围

- 已核实冻结目录有 `build-k01/host/test_kokkos_force`，但没有
  `build-k01/host/test_plugin_load` 和 `libOpenMMKokkosRef.so`。
  不能声称已经具备两项改前 Reference 基线。
- host 模式对拍已存的 `results/P1-4/test_kokkos_force_reference_kasuga01.txt`；
  当前插件装载协议单独验证，没有伪造改前插件装载结果。
- CUDA 模式只读对照 M1 原始日志。脚本成功仅表示原矩阵的条目/判定保持一致；
  尚不证明调度器接入、Tool S C ABI、性能、逐步零拷贝或 G0/G1。
- Kokkos 后端接口仍使用 `Kokkos::Cuda`，本轮未改计算接口；在 M2 验收后进入 M3。

## 离线自检

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s experiments/2026-10-30_M2_validation -p 'test_*.py' -v
bash -n experiments/2026-10-30_M2_validation/run_m2.sh
```

`test_validation.py` 中的改名日志是解析器测试夹具，**不是 M2 实跑结果**。

本轮离线结果：8/8 通过，见 `offline-checks.txt`；另检查脚本语法通过，旧 CMake
在编译器探测前拒绝构建，旧 Python loader 拒绝加载。这些检查均未启动插件计算。
