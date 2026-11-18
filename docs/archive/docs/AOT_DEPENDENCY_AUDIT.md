# AOTInductor 依赖审计（HANDOFF T6，ARCH §7 论断的实测证据）

> **已封存(2026-11-16,按代码核实后清理;用户"完全清理")。不读、不当现状;见 `docs/archive/README.md`。**

> 2026-10-25，登录节点 `openmm_dev`（torch 2.12.0，CPU 导出/加载即可完成依赖论证）。
> 结论先行：**"No Python runtime" ≠ "No LibTorch"** —— AOTInductor 产物在无 Python 解释器的
> 纯 C++ 进程中运行成功，但硬依赖 LibTorch 共享库。ARCH §7.1 术语表的三档区分由此实测成立。

## 1. 实验设置

- 被导出模型：锚点 2 descriptor MLP（`sdk/examples/mlp_anchor/reference.py` 的黄金权重，
  8×32×32×1 tanh，float64）。导出前先做 module==numpy 金标准校验（E 偏差 <1e-9）。
- 导出：`torch.export.export` + `torch._inductor.aoti_compile_and_package` → `anchor2.pt2`
  （409,795 字节，zip 容器，内含编译后的 `.so`）。
- 脚本：`bench/aot_audit.py`（产出 `build/aot_audit/aot_dependency_audit.json`）；
  C++ 加载器：`bench/aoti_min_runner.cpp`。

## 2. 编译产物 .so 的动态依赖（ldd 实测）

| 事实 | 实测结果 |
|---|---|
| 依赖 libpython？ | **否**（无任何 `libpython*` 项） |
| 依赖 LibTorch？ | **是**：`libtorch.so`、`libtorch_cpu.so`（另有 libc/libstdc++ 等系统库） |
| 本节点解析情况 | ldd 显示 NOT FOUND——因为 env 的 `lib/` 不在默认 loader 路径；部署时必须 rpath/LD_LIBRARY_PATH 指向 torch 安装（这正是"打包产物需实测动态链接"的具体形态） |

## 3. 纯 C++ 加载运行（最强证据）

`bench/aoti_min_runner.cpp`（无 Python，直接链 `$CONDA_PREFIX/lib` 下的 libtorch）：

- API：`torch::inductor::AOTIModelPackageLoader` + `model_container_runner_cpu.h`。
- 编译：`g++ -std=c++17 aoti_min_runner.cpp -I$CONDA_PREFIX/include -L$CONDA_PREFIX/lib
  -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$CONDA_PREFIX/lib`
- 运行：`./build/aoti_min_runner build/aot_audit/anchor2.pt2`
- **数值**：C++ 输出 `3.921601581958693`，numpy 金标准 `3.921601581958689`（偏差 4e-15）。

即：无 Python 进程 + 硬链 LibTorch 的完整推理通路已跑通。

## 4. 对 MOLINK 设计的含义（对应 ARCH §7.1 三档术语）

| 档位 | 本审计的证据 |
|---|---|
| No Python runtime | ✅ 成立：产物无 libpython 依赖，C++ 加载器进程无解释器 |
| No LibTorch runtime | ❌ 默认 AOTInductor 路径**不**满足；要宣称此档必须换后端（自写 kernel / 其它 AOT 工具链）并重做本审计 |
| No framework dispatch in hot path | 部分成立：AOTI 产物无 eager dispatcher，但 tensor 分配/内核仍走 LibTorch 运行时 |

工程结论（写入 Phase 2/4 设计约束）：
1. `molink module inspect` 应实测模块 `.so` 的 `ldd` 并把 "libtorch 依赖" 记入
   manifest 校验报告（缓存键 §9.3 已含 "math library ABI"，此处补运行时事实）。
2. 消融 C 行（"去框架化"）的报告口径：AOTInductor 属于 **"No Python"** 档，
   **不属于** "No LibTorch" 档——D/C 对比时不得混用名义。

## 5. 复现

```bash
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python bench/aot_audit.py
$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++ -std=c++17 bench/aoti_min_runner.cpp \
  -I$CONDA_PREFIX/include -L$CONDA_PREFIX/lib -ltorch -ltorch_cpu -lc10 \
  -Wl,-rpath,$CONDA_PREFIX/lib -o build/aoti_min_runner
./build/aoti_min_runner build/aot_audit/anchor2.pt2 dummy
```
