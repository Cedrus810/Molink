# 写一个自己的力模块（molink sdk）— 2026-12-23

> P9 第一步。来源：用户 12-23 贴来的一份复核意见（下面引号里是复核意见的话，不是用户的话；用户没有单独说要做这一项）。P9："独立模块开发 SDK"，"第三方开发模板、自动构建、契约生成、正确性验收"。
> 结果：[`experiments/2026-12-23_sdk/RESULTS.md`](../experiments/2026-12-23_sdk/RESULTS.md)。ABI 没改，做出来的 `.so` 与手写的模块一样用。

## 三步

```bash
molink sdk new my_force          # 生成 my_force/{module.cu, reference.py, CMakeLists.txt},模板直接能编、能过验收
molink sdk build my_force        # 只用 CPU;编译器取 $OPENMM_DIR 或当前 Python 环境里的 conda g++ 与 nvcc
molink sdk check my_force        # 要 GPU 与 MOLINKForce 插件;结果写 my_force/check.json
```

模板有两种（第二种 2026-12-24 在 2080 Ti 上 18 项核对全过）：缺省的 `--kind bonds` 把参数写在 config 里；`molink sdk new my_force --kind particles` 用每粒子参数和一张表。

过了之后，把 `check.json` 里的 `module_graph_instance` 当作 manifest `module_graph` 的实例，就能用在 `molink run`、`molink.forces.attach` 或 `molink.compose` 里。

## 要写的两个文件

**`module.cu`**：一个类，继承 `molink::Module`（`sdk/include/molink/module.hpp`）。

| 要写的 | 做什么 |
|---|---|
| `static capabilities()` | 力的格式（`float32` / `float64` / `int64_fixed_2p32`）、能不能给维里、每原子能量和参数导数、支不支持斜盒子 |
| 构造函数 | 读 `c.config`、分配显存；配置不对就 `throw std::runtime_error("原因")` |
| `enqueue(stream, buffers)` | 只在给的 stream 上发 kernel，不等 GPU |
| `check()`（可选） | 异步错误，如容量溢出；在写输出和 checkpoint 之前被调用 |
| `buffer_contract(name)`（可选） | 与别的模块共享缓冲时的契约（`MODULE_DATAFLOW_DESIGN.md` §9） |

容易写错的地方（验收都会查）：
- `energy`、`virial`、`atom_energies`、`parameter_derivatives`（∂E/∂globals）每次都要写满。float32 / float64 的力缓冲也是，runtime 不清零；只有定点力由 runtime 清零。
- 坐标没有折回盒子，要自己取最近映像（`b.box.image(d, s)`）。
- 全局参数和盒子在 host 上，按值传给 kernel。
- 状态放在实例里，不要放静态变量：同一个进程里会有几个实例。

**`reference.py`**：用 numpy 独立写一遍能量 `energy(x, box, config, g)`，再给几个体系 `cases()`。不用写力。各体系的 `config` 要不一样，否则查不出实例之间误用同一份状态。

## 每粒子参数和表

`module_graph` 的模块可以带两个键，模块在 `b.particle_params`（N×P，行优先，system 序）和 `b.tables` 里读到：

```python
{"library": "…", "config": {…},
 "per_particle": {"names": ["k", "x0", "y0", "z0"], "values": N×4 的列表或 .npy 路径},
 "tables": [{"name": "c", "values": 任意维的列表或 .npy 路径}]}
```

- `reference.py` 的 `cases()` 里写同名的键；`energy()` 的 `config` 里会带上它们。
- 运行中改数值：`force.setParticleParameters` / `setTableValues`，再 `force.updateParametersInContext(context)`。
- 指针只在一次 `enqueue` 内有效，不要存下来。

## 验收查什么

库能不能在这台机器上跑；每个体系的能量和力；改全局参数后立即生效；300 步之后（OpenMM 重排过原子）；自报能给的维里和每原子能量；几个 Context 同时活着、交错评估；System XML 存读。

力和维里的参照由能量函数差分得到。容差现场量：坐标随机动一个 float32 刻度时参照结果的变化 × 10，加差分自身的误差和 float32 输出舍入。模块内部用 float32 大量累加、误差更大时，在 `reference.py` 写 `TOLERANCE = {"energy": …, "force": …}` 放宽。

这里只查"模块与你写的参照一致"。登记准入（换库、换模型时拦下）仍用 HamiltonianIR 的 `admission`。

## 没做

- 邻居表的模板。
- 只产出或读取共享缓冲的模块的模板与验收。
- 只装头文件和工具、不拿整个仓库的独立安装包。

## 有内部状态的模块

两次求值之间要记东西、续跑时要接上的模块，再写三个方法（例子 `experiments/2026-12-23_lifecycle/ema/module.cu`；[约定](DESIGN_2026-12-23_MODULE_LIFECYCLE.md)）：

- `state_format()`：名字带版本，如 `my_bias/2`；没有状态返回空串。
- `save_state()`：状态的字节。
- `load_state(format, data)`：`format` 是保存时的格式；旧版本能转就转，不认识就抛异常。
