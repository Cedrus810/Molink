"""MOLINK observer 连接器 POC(2026-11-15,ZCode)。

对应 docs/JAXPBSA_CONNECTOR_ZCODE.md 步 1–3;独立临时目录,不进 molink 仓、
不改 JAXPBSA(用户 2026-11-15:"开工写到另外一个临时的文件里 别直接动主线")。

- manifest_check:v0.2 契约 observer 组合的独立校验器(步 1)
- channel:传输缝——JSON 头 + 原始字节信封,与 esc.v2 核心字段同构(步 2)
- runtime:父进程 ObserverReporter + 进程/环境(步 2)
- worker:子进程入口,不 import MOLINK 代码(步 2)
- fake_entry:行为测试用的假分析器入口
- jaxpbsa_entry:JAXPBSA 侧入口的临时副本(正式版 = jaxpbsa/molink_entry.py,步 3)
"""
