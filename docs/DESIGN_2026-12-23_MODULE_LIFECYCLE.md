# 模块的身份、内部状态与换模型后的续跑（P14 第一步）— 2026-12-23

> 来源：用户 12-23 贴来的第三份复核意见（引号里是复核意见的话，不是用户的话）："模块持久化与生命周期：内部状态导出、迁移、替换历史、缓存失效、联合恢复"，"让动态替换、批量执行、正常积分、观测和恢复全部服从统一的模块身份与版本管理"。
> 结果：[`experiments/2026-12-23_lifecycle/RESULTS.md`](../experiments/2026-12-23_lifecycle/RESULTS.md)。需要插件 `df-20261223c`。

## 1. 身份：以 Context 为准

几个 Context 可以共用一个 System，也就共用一个 `MOLINKForce`；`replaceModule` 只换一个 Context，而 Force 上写的是最后一次换的配置。所以"正在用哪个模块"要问 Context：

```python
from molink.forces import lifecycle
lifecycle.identity(force, context, m)   # {"library", "config", "generation"};generation 从 1 起,每换一次加 1
```

用它的地方：`replace_module`（换不成时回到这个 Context 自己原来的模块）、`States(batch=…)`（换过就重建批量模型）、`run.json` 的 `loaded`。比较时连 generation 一起比：同一个目录重新导出后再替换，配置文本不变，模型变了。

## 2. 内部状态（ABI minor 3）

模块在两次求值之间记着、续跑时要接上的东西。三个可选符号，要么都有要么都没有：`molink_module_state_format`（名字带版本，如 `my_bias/2`）、`molink_module_save_state`、`molink_module_load_state`。SDK 里对应 `Module` 的 `state_format()`、`save_state()`、`load_state(format, data)`，例子 `experiments/2026-12-23_lifecycle/ema/module.cu`。

- 读的时候给的是**保存时**的格式：模块自己决定能不能转换旧版本；不接受就抛错，状态不变。
- 替换时旧状态交给新模块，新模块不接受就不换；`replace_module(..., state="fresh")` 丢掉旧状态。
- 替换的试算、`States` 的求值不留在历史里：算完把状态放回去。
- `lifecycle.save(context)` / `load(context, data)` 存取一个 Context 里全部模块的状态，与 `context.createCheckpoint` 一起用。

一步里模块可能被求值不止一次（写能量、观测、恒压尝试移动），状态按"次数"推进的模块要自己考虑这一点。

## 3. `molink run`：按步号换模型

```yaml
replace:
  - {at: 50000, component: ml, model_dirs: [新模型的几种导出]}
```

- 第 `at` 步的输出之后换，从下一步起用新模型；恢复点里已经是换过的。
- 开跑前就核对每个新模型能不能换上（导出形式、原子数、周期性、全局参数），不等到那一步。
- 同一步上的顺序：report → observe → states → update → replace → save。
- `state.json` 记 `replaced`（换过什么）和 `modules`（状态文件 `modules_<step>.npz`，有大小和 sha256）。续跑先换成当时用的模型，再读状态。
- 恢复点**之前**的替换改了就拒绝续跑；之后的可以增删改，所以可以先跑着，再决定什么时候换。
- 换了之后势能面变了，总能量会跳。

## 4. 单位

收坐标和盒子的入口（`BatchModel`、`States.evaluate_frames`、`molink run` 的 driver、准入、组合暖机）统一经 `molink.units.nm`：数当作 nm，OpenMM 的 Quantity 换算成 nm，不是长度单位就报错。以前 `np.asarray` 会静默丢掉单位，10 Å 变成 10 nm。

## 没做

- `SegmentRunner` / `SidecarRunner` 的恢复点里存模块状态：要先通知 openmm-ES。
- jax_mlp、edge_builder、KERNELCRAFT 的模块没有内部状态，没有加。
- 替换非 jax_mlp 组件的步号事件（Python 里可以用 `replace_module`）。
