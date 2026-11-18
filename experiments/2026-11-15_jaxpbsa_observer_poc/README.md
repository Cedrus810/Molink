# POC:MOLINK ↔ JAXPBSA 连接器(2026-11-15,ZCode)

对应 `molink/docs/JAXPBSA_CONNECTOR_ZCODE.md` 步 1–3。**独立临时目录:不进
molink 仓、不改 JAXPBSA**(用户 2026-11-15:"开工写到另外一个临时的文件里
别直接动主线 主线我在v2呢")。两边的仓库都只读。

## 结构

| 文件 | 是什么 |
|---|---|
| `molink_poc/manifest_check.py` | 步 1:v0.2 契约 observer 组合的独立校验器(不动主线 `molink/manifest.py`) |
| `molink_poc/channel.py` | 传输缝:JSON 头 + 原始字节信封(不传 pickle;字段与 esc.v2 核心同构,R3 换通道只动这里) |
| `molink_poc/runtime.py` | 步 2:父进程 `ObserverReporter` + 进程/环境 + 背压 + 计时 + 父侧落盘 |
| `molink_poc/worker.py` | 步 2:子进程入口,除本包外不 import MOLINK 代码 |
| `molink_poc/fake_entry.py` | 行为测试用的假分析器(复刻 jaxpbsa `ControlledAnalyzer`) |
| `molink_poc/jaxpbsa_entry.py` | 步 3:JAXPBSA 侧入口的临时副本(正式版 = `jaxpbsa/molink_entry.py`,两新文件、不改现有文件) |
| `manifests/*.yaml` | observer manifest 示例(fake / jaxpbsa 各一) |
| `tests/` | 步 1 校验器测试、步 2 照搬的 14 个行为测试、步 3 A2 对照 |

## 跑

```bash
# 181,openmm_dev(生产环境,只读使用,不装任何东西)
cd ~/molink/experiments/2026-11-15_jaxpbsa_observer_poc   # 2026-11-15 由 ~/poc_2026-11-15_molink_observer 挪入(用户:"直接mv进去")
~/miniforge3/envs/openmm_dev/bin/python -m pytest tests/test_manifest.py tests/test_runtime.py -q   # 快,~3 s
~/miniforge3/envs/openmm_dev/bin/python -m pytest tests/test_jaxpbsa_entry.py -q                    # A2,~20 s(起 jax)
```

结果与偏离记录见 `RESULTS.md`。验收:`molink/docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md`;
验收后修复记在 `RESULTS.md` §6(2026-11-15 用户交给 kasuga 窗口:"已经 handoff 给你了")。
