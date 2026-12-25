# 模块开发 SDK — 2026-12-23

用法：[`docs/SDK_MODULE_GUIDE.md`](../../docs/SDK_MODULE_GUIDE.md)。180（2080 Ti），插件 `20261222r`，`run_gpu.sh`，输出在 `out/`。

**结论：模板生成后不改一个字就能编译、通过验收；6 个故意写错的模块全部被抓住。5090 没测。**

| 模块 | 结果 |
|---|---|
| `demo_bonds`（`molink sdk new` 的原样输出），CUDA 与 Reference 平台 | 各 17 项通过 |
| `sign`：一个原子的力符号反了 | 抓住，9 项不过 |
| `image`：不取最近映像 | 抓住，5 项 |
| `accumulates`：能量没清零，逐次累加 | 抓住，8 项 |
| `virial`：维里少一半 | 抓住，2 项 |
| `global`：不用全局参数 | 抓住，3 项 |
| `shared_state`：几个实例共用一份键表 | 抓住，1 项 |

- `shared_state` 第一次**没有**抓住：当时模板里三个体系的 config 相同，共用状态看不出来。现在模板各体系用不同的键参数；作者给的体系 config 全相同时，工具会说明这一项查不出来。
- 错误模块由 `make_broken.py` 在模板上各改一处生成。
- 编译一个模块 CPU 只用约 12 s；host-a 上 NFS 冷启动时要 3 分钟。
