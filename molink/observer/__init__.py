"""MOLINK observer 连接器(契约 v0.2:kind observer + timing lagged + process sidecar + adapter python_callable)。

2026-11-16 由 PoC `experiments/2026-11-15_jaxpbsa_observer_poc/molink_poc/` 拷入(PoC 目录原样保留作证据)。
设计:`docs/JAXPBSA_OBSERVER_DESIGN.md`、`docs/archive/docs/JAXPBSA_CONNECTOR_ZCODE.md`;验收:`docs/archive/docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md`。

- manifest_v02:v0.2 observer 组合的校验器(与只认 v0.1 的 `molink/manifest.py` 分开,尚未合并)
- channel:传输——JSON 头 + 原始字节信封(本机 socketpair;与 esc.v2 核心字段同构)
- reporter:父进程 `ObserverReporter`、worker 环境、常驻 worker 池(resident)
- worker:子进程入口(`python -m molink.observer.worker <fd>`)
- entries/jaxpbsa:JAXPBSA 入口(暂放 MOLINK 侧;JAXPBSA 仓一行未改)
- entries/fake:行为测试用的假分析器
- manifests/:jaxpbsa_observer.yaml、fake_observer.yaml

本包不由 `molink/__init__.py` 导入:`import molink` 的行为与之前相同。
"""
