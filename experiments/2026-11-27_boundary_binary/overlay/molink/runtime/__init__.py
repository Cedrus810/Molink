"""MOLINK 通用作业 runtime:段循环、worker 进程、消息层、联合 checkpoint(docs/RUNTIME_DESIGN.md)。

从 openmm-ES 提取的通用部分(提取不重写,出处与逐文件 sha256 见 EXTRACTION.md):

    transport/   esc.v2 消息 schema + ZeroMQ ROUTER/DEALER 通道
    client       MD 侧 SidecarClient:序号、pending 重放、丢包检测、崩溃重启
    process      SidecarProcess:worker 子进程启动(PID 记账、环境设置)
    state_store  sidecar 日志存储:work 目录 + 持久镜像、截断、incarnation

段循环与 worker(segment/sidecar_runner/worker/multi/multiwalker/trajectory)随 R2 提取。
本包 __init__ 不导入任何子模块:pyzmq 等依赖只在显式导入对应子模块时加载,`import molink` 保持轻量。
"""
